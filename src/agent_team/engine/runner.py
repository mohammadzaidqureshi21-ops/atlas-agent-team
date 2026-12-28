"""Mission Runner executing grill, plan, team, and goal workflows with replay & controls."""

from __future__ import annotations

import threading
import time
from typing import Any

from agent_team.agents.playbooks import PlaybookEngine, StepOutput
from agent_team.agents.registry import AgentRegistry
from agent_team.config import AppConfig
from agent_team.db import Database, utc_now_iso
from agent_team.engine.budgets import BudgetExceededError, BudgetTracker
from agent_team.engine.bus import EventBus
from agent_team.engine.dag import MissionDAG, TaskNode, toposort_batches
from agent_team.engine.gates import GateEvaluator
from agent_team.engine.planner import Planner, PlanResult
from agent_team.language import IntakeBrief, enforce_english_output, normalize_intake
from agent_team.providers.base import ProviderError, ProviderSelection
from agent_team.providers.local_deterministic import LocalDeterministicProvider
from agent_team.providers.registry import ProviderRegistry
from agent_team.schemas import AutonomyMode, ExecutionEnvelope, MissionMode, RunRecord
from agent_team.security.approvals import ApprovalService
from agent_team.security.sandbox import PathSandbox
from agent_team.security.secrets import SecretScanner
from agent_team.tools import RunContext, ToolRegistry, build_default_tool_registry


class Runner:
    """Coordinates planning, DAG execution, QA loops, budgets, approvals, and persistence."""

    def __init__(
        self,
        config: AppConfig,
        db: Database | None = None,
        *,
        provider_registry: ProviderRegistry | None = None,
        agent_registry: AgentRegistry | None = None,
        tool_registry: ToolRegistry | None = None,
        playbook_engine: PlaybookEngine | None = None,
    ) -> None:
        self.config = config
        self.config.data_dir.mkdir(parents=True, exist_ok=True)
        self.config.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.db = db or Database(config.db_path)
        self.db.migrate()
        self.sandbox = PathSandbox(config.workspace_dir)
        self.scanner = SecretScanner()
        self.approvals = ApprovalService(self.db, scanner=self.scanner)
        self.agents = agent_registry or AgentRegistry()
        self.tools = tool_registry or build_default_tool_registry(self.agents.allowlists())
        self.providers = provider_registry or ProviderRegistry.from_config(config)
        self.playbooks = playbook_engine or PlaybookEngine()
        self.planner = Planner(self.agents)
        self.events = EventBus(self.db)
        self.gate_eval = GateEvaluator()
        self._cancel_flags: set[str] = set()
        self._lock = threading.Lock()

    def _is_cancelled(self, run_id: str) -> bool:
        with self._lock:
            if run_id in self._cancel_flags:
                return True
        rec = self.db.get_run(run_id)
        return rec is not None and rec.status == "cancelled"

    def _make_envelope(
        self,
        *,
        selection: Any,
        intake: IntakeBrief,
        tool_executions: list[Any],
        citations: list[Any],
        limitations: list[str],
    ) -> ExecutionEnvelope:
        dedup_limits: list[str] = []
        for lim in limitations:
            if lim and lim not in dedup_limits:
                dedup_limits.append(lim)
        return ExecutionEnvelope(
            execution_engine=selection.execution_engine,
            provider=selection.provider_name,
            model=selection.model,
            is_simulated=False,
            fallback_used=selection.fallback_used,
            fallback_reason=selection.fallback_reason,
            input_language=intake.input_language,
            output_language="en",
            translation_mode=intake.translation_mode,
            tool_executions=tool_executions,
            citations=citations,
            limitations=dedup_limits,
        )

    def start_mission(
        self,
        user_input: str,
        *,
        mode: MissionMode = "team",
        engine: str | None = None,
        provider: str | None = None,
        strict_provider: bool | None = None,
        autonomy: AutonomyMode | None = None,
        max_cycles: int = 3,
        max_steps: int = 20,
        max_tokens: int = 50_000,
        max_tool_calls: int = 50,
        max_seconds: float = 120.0,
    ) -> RunRecord:
        """Create and execute a mission synchronously across grill, plan, team, or goal mode."""
        if not isinstance(user_input, str) or not user_input.strip():
            raise ValueError("Mission input must not be empty or whitespace-only.")
        if int(max_cycles) < 1:
            raise ValueError("max_cycles must be >= 1.")
        if int(max_steps) < 1:
            raise ValueError("max_steps must be >= 1.")
        if int(max_tokens) < 1:
            raise ValueError("max_tokens must be >= 1.")
        if int(max_tool_calls) < 1:
            raise ValueError("max_tool_calls must be >= 1.")
        if float(max_seconds) <= 0:
            raise ValueError("max_seconds must be > 0.")

        eff_engine = engine or self.config.default_engine
        eff_provider = provider or self.config.default_provider
        eff_strict = self.config.strict_provider if strict_provider is None else strict_provider
        eff_autonomy: AutonomyMode = autonomy or self.config.default_autonomy  # type: ignore[assignment]
        eff_max_cycles = max(1, int(max_cycles)) if mode == "goal" else 1

        intake = normalize_intake(user_input)
        selection = self.providers.select(
            engine=eff_engine, provider=eff_provider, strict_provider=eff_strict
        )

        mission = self.db.create_mission(
            original_input=intake.original_text,
            normalized_input=intake.normalized_text,
            mode=mode,
            input_language=intake.input_language,
            autonomy=eff_autonomy,
        )
        budget_tracker = BudgetTracker(
            max_steps=max_steps,
            max_tokens=max_tokens,
            max_tool_calls=max_tool_calls,
            max_seconds=max_seconds,
        )
        run = self.db.create_run(
            mode=mode,
            mission_id=mission.mission_id,
            execution_engine=selection.execution_engine,
            provider=selection.provider_name,
            model=selection.model,
            fallback_used=selection.fallback_used,
            fallback_reason=selection.fallback_reason,
            input_language=intake.input_language,
            translation_mode=intake.translation_mode,
            autonomy=eff_autonomy,
            max_cycles=eff_max_cycles,
            budget=budget_tracker.snapshot(),
        )
        self.db.create_message(
            role="user",
            sender="user",
            content=intake.original_text,
            run_id=run.run_id,
            message_type="request",
            metadata={"input_language": intake.input_language},
        )
        self.events.publish(
            run.run_id,
            "run.started",
            {
                "mission_id": mission.mission_id,
                "mode": mode,
                "execution_engine": selection.execution_engine,
                "provider": selection.provider_name,
                "fallback_used": selection.fallback_used,
                "input_language": intake.input_language,
            },
        )
        self.db.append_audit(
            "chief_of_staff",
            "mission.started",
            run.run_id,
            {"mode": mode, "autonomy": eff_autonomy, "engine": selection.execution_engine},
            run_id=run.run_id,
        )

        plan = self.planner.build(intake, mode)
        self.events.publish(run.run_id, "plan.created", plan.model_dump(mode="json"))

        if mode in {"grill", "plan"}:
            return self._finish_preview_mode(
                run=run,
                mission_id=mission.mission_id,
                intake=intake,
                selection=selection,
                plan=plan,
                budget_tracker=budget_tracker,
                allow_auto_fallback=(eff_engine == "auto"),
            )

        assert plan.dag is not None
        return self._execute_dag_run(
            run=run,
            mission_id=mission.mission_id,
            intake=intake,
            selection=selection,
            dag=plan.dag,
            autonomy=eff_autonomy,
            budget_tracker=budget_tracker,
            max_cycles=eff_max_cycles,
            allow_auto_fallback=(eff_engine == "auto"),
        )

    def _finish_preview_mode(
        self,
        *,
        run: RunRecord,
        mission_id: str,
        intake: IntakeBrief,
        selection: Any,
        plan: PlanResult,
        budget_tracker: BudgetTracker,
        allow_auto_fallback: bool = False,
    ) -> RunRecord:
        lines: list[str] = [f"# {plan.mode.title()} Preview", "", plan.summary, ""]
        if plan.mode == "grill":
            lines.append("## Clarifying Questions")
            for q in plan.questions:
                lines.append(f"- **[{q.id}, P{q.priority}]** {q.question}")
                lines.append(f"  - *Recommended default:* {q.recommended_default}")
        elif plan.dag is not None:
            lines.append("## Planned Task DAG")
            for node in plan.dag.nodes:
                deps = ", ".join(node.depends_on) or "none"
                lines.append(f"- **`{node.task_id}`** ({node.agent_id}, risk `{node.risk_tier}`, deps: {deps}): {node.title}")
            lines.append(f"\n**Critical Path:** {' -> '.join(plan.critical_path)}")
            if plan.expected_approvals:
                lines.append(f"**Expected Approvals:** {', '.join(plan.expected_approvals)}")
            else:
                lines.append("**Expected Approvals:** None (read/analyze only).")
        lines.append("\n## Assumptions")
        for a in plan.assumptions:
            lines.append(f"- {a}")

        limits = list(intake.notes)
        if selection.execution_engine == "live-llm":
            from agent_team.providers.base import ProviderRequest

            try:
                resp = selection.provider.complete(
                    ProviderRequest(
                        system_prompt="Provide a concise English preview summary. Always respond strictly in English.",
                        user_prompt="\n".join(lines),
                        max_tokens=512,
                    )
                )
                if resp.text.strip():
                    lines.extend(["", "## Executive Preview", resp.text.strip()])
                if resp.model:
                    selection = ProviderSelection(
                        provider=selection.provider,
                        execution_engine=selection.execution_engine,
                        provider_name=selection.provider_name,
                        model=resp.model,
                        fallback_used=selection.fallback_used,
                        fallback_reason=selection.fallback_reason,
                    )
                budget_tracker.consume(tokens=resp.input_tokens + resp.output_tokens)
            except ProviderError as prov_exc:
                if not allow_auto_fallback:
                    now = utc_now_iso()
                    redacted_err, _ = self.scanner.redact(str(prov_exc))
                    failed = self.db.update_run(
                        run.run_id,
                        status="failed",
                        summary=redacted_err,
                        error=redacted_err,
                        budget=budget_tracker.snapshot(),
                        limitations=limits,
                        started_at=now,
                        finished_at=now,
                    )
                    self.db.update_mission_status(mission_id, "failed")
                    self.events.publish(run.run_id, "run.failed", {"error": redacted_err})
                    assert failed is not None
                    return failed
                reason = f"Live provider '{selection.provider_name}' failed: {prov_exc}"
                local_prov = LocalDeterministicProvider()
                selection = ProviderSelection(
                    provider=local_prov,
                    execution_engine="local-deterministic",
                    provider_name="none",
                    model=local_prov.default_model,
                    fallback_used=True,
                    fallback_reason=reason,
                )
                limits.append(reason)
                self.events.publish(run.run_id, "provider.fallback", {"reason": reason, "new_engine": "local-deterministic"})

        md, _ = enforce_english_output("\n".join(lines), fallback_summary=plan.summary)
        if selection.execution_engine == "local-deterministic":
            limits.append("Executed with local-deterministic engine (no live LLM API call).")
        env = self._make_envelope(
            selection=selection,
            intake=intake,
            tool_executions=[],
            citations=[],
            limitations=limits,
        )
        self.db.create_artifact(
            name=f"{plan.mode}-preview.md",
            content=md,
            kind="markdown",
            mime_type="text/markdown",
            run_id=run.run_id,
            agent_id="chief_of_staff",
            envelope=env.model_dump(mode="json"),
        )
        self.db.create_message(
            role="assistant",
            sender="chief_of_staff",
            content=md,
            run_id=run.run_id,
            message_type="question" if plan.mode == "grill" else "plan",
            metadata={"envelope": env.model_dump(mode="json")},
        )
        now = utc_now_iso()
        updated = self.db.update_run(
            run.run_id,
            status="completed",
            current_cycle=1,
            execution_engine=selection.execution_engine,
            provider=selection.provider_name,
            model=selection.model,
            fallback_used=selection.fallback_used,
            fallback_reason=selection.fallback_reason,
            summary=plan.summary,
            budget=budget_tracker.snapshot(),
            limitations=limits,
            started_at=now,
            finished_at=now,
        )
        self.db.update_mission_status(mission_id, "completed")
        self.events.publish(run.run_id, "run.completed", {"status": "completed", "summary": plan.summary})
        assert updated is not None
        return updated

    def _execute_dag_run(
        self,
        *,
        run: RunRecord,
        mission_id: str | None,
        intake: IntakeBrief,
        selection: Any,
        dag: MissionDAG,
        autonomy: AutonomyMode,
        budget_tracker: BudgetTracker,
        max_cycles: int,
        reuse_outputs: dict[str, StepOutput] | None = None,
        allow_auto_fallback: bool = False,
    ) -> RunRecord:
        started_iso = run.started_at or utc_now_iso()
        self.db.update_run(run.run_id, status="running", started_at=started_iso)
        batches = toposort_batches(dag)

        # Persist DAG tasks on initial run (namespaced by mission_id to prevent PK collisions).
        db_task_id_map: dict[str, str] = {}
        if mission_id:
            for node in dag.nodes:
                db_task_id_map[node.task_id] = f"{mission_id}_{node.task_id}"
            if not self.db.list_tasks(mission_id=mission_id):
                for node in dag.nodes:
                    self.db.create_task(
                        title=node.title,
                        task_id=db_task_id_map[node.task_id],
                        mission_id=mission_id,
                        agent_id=node.agent_id,
                        description=node.description,
                        risk_tier=node.risk_tier,
                        depends_on=[db_task_id_map[d] for d in node.depends_on],
                    )

        all_limitations: list[str] = list(intake.notes)
        all_tool_execs: list[Any] = []
        all_citations: list[Any] = []
        outputs_by_task: dict[str, StepOutput] = dict(reuse_outputs or {})
        final_verdict_summary = ""
        cycle = run.current_cycle

        try:
            for cycle_idx in range(cycle + 1, max_cycles + 1):
                cycle = cycle_idx
                self.db.update_run(run.run_id, current_cycle=cycle)
                self.events.publish(run.run_id, "cycle.started", {"cycle": cycle, "max_cycles": max_cycles})

                for batch in batches:
                    if self._is_cancelled(run.run_id):
                        return self._mark_cancelled(run.run_id, mission_id, budget_tracker, all_limitations)

                    for node in batch:
                        if self._is_cancelled(run.run_id):
                            return self._mark_cancelled(run.run_id, mission_id, budget_tracker, all_limitations)
                        if cycle_idx == 1 and node.task_id in outputs_by_task:
                            continue

                        budget_tracker.consume(steps=1)
                        agent_spec = self.agents.get(node.agent_id)
                        step = self.db.create_step(
                            run_id=run.run_id,
                            task_id=db_task_id_map.get(node.task_id) if mission_id else None,
                            agent_id=node.agent_id,
                            execution_engine=selection.execution_engine,
                            provider=selection.provider_name,
                            model=selection.model,
                            status="running",
                            input_payload={"title": node.title, "cycle": cycle},
                            started_at=utc_now_iso(),
                        )
                        self.events.publish(
                            run.run_id,
                            "step.started",
                            {"step_id": step.step_id, "task_id": node.task_id, "agent_id": node.agent_id, "cycle": cycle},
                        )

                        run_ctx = RunContext(
                            config=self.config,
                            db=self.db,
                            sandbox=self.sandbox,
                            approvals=self.approvals,
                            scanner=self.scanner,
                            autonomy=autonomy,
                            run_id=run.run_id,
                            step_id=step.step_id,
                        )
                        upstream = [outputs_by_task[d] for d in node.depends_on if d in outputs_by_task]
                        try:
                            step_out = self.playbooks.execute_task(
                                agent_spec,
                                task_id=node.task_id,
                                title=node.title,
                                description=node.description,
                                intake=intake,
                                upstream_outputs=upstream,
                                provider_selection=selection,
                                tool_registry=self.tools,
                                run_ctx=run_ctx,
                            )
                        except ProviderError as prov_exc:
                            if not allow_auto_fallback or selection.execution_engine != "live-llm":
                                raise
                            reason = f"Live provider '{selection.provider_name}' failed: {prov_exc}"
                            local_prov = LocalDeterministicProvider()
                            selection = ProviderSelection(
                                provider=local_prov,
                                execution_engine="local-deterministic",
                                provider_name="none",
                                model=local_prov.default_model,
                                fallback_used=True,
                                fallback_reason=reason,
                            )
                            all_limitations.append(reason)
                            self.db.update_run(
                                run.run_id,
                                execution_engine="local-deterministic",
                                provider="none",
                                model=local_prov.default_model,
                                fallback_used=True,
                                fallback_reason=reason,
                            )
                            self.events.publish(
                                run.run_id,
                                "provider.fallback",
                                {"reason": reason, "new_engine": "local-deterministic"},
                            )
                            step_out = self.playbooks.execute_task(
                                agent_spec,
                                task_id=node.task_id,
                                title=node.title,
                                description=node.description,
                                intake=intake,
                                upstream_outputs=upstream,
                                provider_selection=selection,
                                tool_registry=self.tools,
                                run_ctx=run_ctx,
                            )
                        budget_tracker.consume(
                            tokens=step_out.tokens_used,
                            tool_calls=len(step_out.tool_executions),
                        )

                        outputs_by_task[node.task_id] = step_out
                        all_tool_execs.extend(step_out.tool_executions)
                        all_citations.extend(step_out.citations)
                        all_limitations.extend(step_out.limitations)

                        env = self._make_envelope(
                            selection=selection,
                            intake=intake,
                            tool_executions=step_out.tool_executions,
                            citations=step_out.citations,
                            limitations=step_out.limitations,
                        )
                        for art in step_out.artifacts:
                            self.db.create_artifact(
                                name=str(art["name"]),
                                content=str(art["content"]),
                                kind=str(art.get("kind", "markdown")),
                                mime_type=str(art.get("mime_type", "text/markdown")),
                                run_id=run.run_id,
                                step_id=step.step_id,
                                agent_id=node.agent_id,
                                envelope=env.model_dump(mode="json"),
                            )

                        self.db.update_step(
                            step.step_id,
                            status=step_out.status,
                            output_payload={"summary": step_out.summary, "markdown": step_out.markdown},
                            tool_executions=[t.model_dump(mode="json") for t in step_out.tool_executions],
                            citations=[c.model_dump(mode="json") for c in step_out.citations],
                            limitations=step_out.limitations,
                            tokens_used=step_out.tokens_used,
                            duration_ms=step_out.duration_ms,
                            error=step_out.error,
                            finished_at=utc_now_iso(),
                        )
                        self.db.create_message(
                            role="agent",
                            sender=node.agent_id,
                            recipient="chief_of_staff",
                            content=step_out.markdown,
                            run_id=run.run_id,
                            step_id=step.step_id,
                            message_type="result",
                            metadata={"task_id": node.task_id, "cycle": cycle},
                        )
                        persisted_tid = db_task_id_map.get(node.task_id)
                        if persisted_tid and self.db.get_task(persisted_tid):
                            self.db.update_task_status(persisted_tid, "completed" if step_out.status == "completed" else step_out.status)
                        self.events.publish(
                            run.run_id,
                            "step.completed",
                            {"step_id": step.step_id, "task_id": node.task_id, "agent_id": node.agent_id, "summary": step_out.summary},
                        )

                # Independent QA gate check after completing the DAG batch cycle.
                gate_ctx = RunContext(
                    config=self.config,
                    db=self.db,
                    sandbox=self.sandbox,
                    approvals=self.approvals,
                    scanner=self.scanner,
                    autonomy=autonomy,
                    run_id=run.run_id,
                )
                verdict = self.gate_eval.evaluate(list(outputs_by_task.values()), intake, self.tools, gate_ctx)
                final_verdict_summary = f"QA Gate {verdict.verdict} ({verdict.score}/5.0)"
                self.events.publish(run.run_id, "gate.evaluated", {"cycle": cycle, **verdict.model_dump()})
                if run.mode != "goal" or verdict.verdict == "PASS":
                    break

            # Synthesize final executive English summary artifact.
            synth_lines = [
                f"# Mission Summary ({run.mode.title()} Mode)",
                "",
                f"- **Execution Engine:** `{selection.execution_engine}` (provider: `{selection.provider_name}`, model: `{selection.model}`)",
                f"- **Input Language:** `{intake.input_language}` | **Output Language:** `en`",
                f"- **Cycles Completed:** {cycle}/{max_cycles} | **Gate:** {final_verdict_summary or 'N/A'}",
                "",
            ]
            for tid, out in outputs_by_task.items():
                synth_lines.append(out.markdown)
                synth_lines.append("")
            final_md, _ = enforce_english_output("\n".join(synth_lines).strip(), fallback_summary=final_verdict_summary)
            final_env = self._make_envelope(
                selection=selection,
                intake=intake,
                tool_executions=all_tool_execs,
                citations=all_citations,
                limitations=all_limitations,
            )
            self.db.create_artifact(
                name="mission-summary.md",
                content=final_md,
                kind="markdown",
                mime_type="text/markdown",
                run_id=run.run_id,
                agent_id="chief_of_staff",
                envelope=final_env.model_dump(mode="json"),
            )
            self.db.create_message(
                role="assistant",
                sender="chief_of_staff",
                content=final_md,
                run_id=run.run_id,
                message_type="result",
                metadata={"envelope": final_env.model_dump(mode="json")},
            )
            summary_text = f"Completed {len(outputs_by_task)} task(s) across {cycle} cycle(s). {final_verdict_summary}."
            updated = self.db.update_run(
                run.run_id,
                status="completed",
                current_cycle=cycle,
                summary=summary_text,
                budget=budget_tracker.snapshot(),
                limitations=final_env.limitations,
                finished_at=utc_now_iso(),
            )
            if mission_id:
                self.db.update_mission_status(mission_id, "completed")
            self.events.publish(run.run_id, "run.completed", {"status": "completed", "summary": summary_text})
            assert updated is not None
            return updated

        except BudgetExceededError as exc:
            updated = self.db.update_run(
                run.run_id,
                status="budget_exceeded",
                current_cycle=cycle,
                summary=str(exc),
                error=str(exc),
                budget=budget_tracker.snapshot(),
                limitations=all_limitations,
                finished_at=utc_now_iso(),
            )
            if mission_id:
                self.db.update_mission_status(mission_id, "budget_exceeded")
            self.events.publish(run.run_id, "run.budget_exceeded", {"error": str(exc), "dimension": exc.dimension})
            assert updated is not None
            return updated
        except Exception as exc:  # noqa: BLE001
            redacted_err, _ = self.scanner.redact(f"{type(exc).__name__}: {exc}")
            updated = self.db.update_run(
                run.run_id,
                status="failed",
                current_cycle=cycle,
                summary=redacted_err,
                error=redacted_err,
                budget=budget_tracker.snapshot(),
                limitations=all_limitations,
                finished_at=utc_now_iso(),
            )
            if mission_id:
                self.db.update_mission_status(mission_id, "failed")
            self.events.publish(run.run_id, "run.failed", {"error": redacted_err})
            assert updated is not None
            return updated

    def _mark_cancelled(
        self,
        run_id: str,
        mission_id: str | None,
        budget_tracker: BudgetTracker,
        limitations: list[str],
    ) -> RunRecord:
        updated = self.db.update_run(
            run_id,
            status="cancelled",
            summary="Run cancelled by operator request.",
            budget=budget_tracker.snapshot(),
            limitations=limitations,
            finished_at=utc_now_iso(),
        )
        if mission_id:
            self.db.update_mission_status(mission_id, "cancelled")
        self.events.publish(run_id, "run.cancelled", {"status": "cancelled"})
        assert updated is not None
        return updated

    def cancel_run(self, run_id: str) -> RunRecord:
        run = self.db.get_run(run_id)
        if run is None:
            raise KeyError(f"Run {run_id!r} not found.")
        with self._lock:
            self._cancel_flags.add(run_id)
        if run.status in {"completed", "failed", "cancelled", "budget_exceeded"}:
            return run
        updated = self.db.update_run(
            run_id,
            status="cancelled",
            summary="Run cancelled by operator request.",
            finished_at=utc_now_iso(),
        )
        if run.mission_id:
            self.db.update_mission_status(run.mission_id, "cancelled")
        self.events.publish(run_id, "run.cancelled", {"status": "cancelled"})
        assert updated is not None
        return updated

    def resume_run(self, run_id: str) -> RunRecord:
        run = self.db.get_run(run_id)
        if run is None:
            raise KeyError(f"Run {run_id!r} not found.")
        if run.status == "completed":
            return run
        mission = self.db.get_mission(run.mission_id) if run.mission_id else None
        user_input = mission.original_input if mission else ""
        intake = normalize_intake(user_input)
        selection = self.providers.select(
            engine=run.execution_engine,
            provider=run.provider,
            strict_provider=False,
        )
        plan = self.planner.build(intake, run.mode)
        if plan.dag is None:
            return run
        reuse: dict[str, StepOutput] = {}
        for step in self.db.list_steps(run_id):
            if step.status == "completed" and step.task_id:
                reuse[step.task_id] = StepOutput(
                    agent_id=step.agent_id,
                    task_id=step.task_id,
                    title=step.task_id,
                    summary=str(step.output_payload.get("summary") or step.task_id),
                    markdown=str(step.output_payload.get("markdown") or ""),
                    status="completed",
                )
        tracker = BudgetTracker()
        self.events.publish(run_id, "run.resumed", {"reused_steps": len(reuse)})
        return self._execute_dag_run(
            run=run,
            mission_id=run.mission_id,
            intake=intake,
            selection=selection,
            dag=plan.dag,
            autonomy=run.autonomy,
            budget_tracker=tracker,
            max_cycles=run.max_cycles,
            reuse_outputs=reuse,
        )

    def retry_run(self, run_id: str, *, from_task_id: str | None = None) -> RunRecord:
        run = self.db.get_run(run_id)
        if run is None:
            raise KeyError(f"Run {run_id!r} not found.")
        mission = self.db.get_mission(run.mission_id) if run.mission_id else None
        intake = normalize_intake(mission.original_input if mission else "")
        selection = self.providers.select(
            engine=run.execution_engine,
            provider=run.provider,
            strict_provider=False,
        )
        plan = self.planner.build(intake, run.mode)
        if plan.dag is None:
            return run
        reuse: dict[str, StepOutput] = {}
        if from_task_id:
            node_ids = set(plan.dag.node_map().keys())
            existing_task_ids = {s.task_id for s in self.db.list_steps(run_id) if s.task_id}
            if from_task_id not in node_ids and from_task_id not in existing_task_ids:
                raise ValueError(f"Unknown from_task_id {from_task_id!r} for run {run_id!r}.")
            for step in self.db.list_steps(run_id):
                if step.status == "completed" and step.task_id and step.task_id != from_task_id:
                    reuse[step.task_id] = StepOutput(
                        agent_id=step.agent_id,
                        task_id=step.task_id,
                        title=step.task_id,
                        summary=str(step.output_payload.get("summary") or step.task_id),
                        markdown=str(step.output_payload.get("markdown") or ""),
                        status="completed",
                    )
        tracker = BudgetTracker()
        reset_run = self.db.update_run(run_id, status="queued", current_cycle=0, error=None)
        assert reset_run is not None
        self.events.publish(run_id, "run.retried", {"from_task_id": from_task_id, "reused_steps": len(reuse)})
        return self._execute_dag_run(
            run=reset_run,
            mission_id=run.mission_id,
            intake=intake,
            selection=selection,
            dag=plan.dag,
            autonomy=run.autonomy,
            budget_tracker=tracker,
            max_cycles=run.max_cycles,
            reuse_outputs=reuse,
        )


__all__ = ["Runner"]
