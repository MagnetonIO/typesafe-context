"""
Enterprise Platform Example - TypeSafe Context Engineering

For large organizations building AI-native platforms.
Multi-tenant, audit trails, governance, and scale.

Key patterns:
- Type registries for governance
- Audit trails and compliance
- Multi-tenant memory isolation
- Rate limiting and cost management
- A/B testing of prompts
"""

from pydantic import BaseModel, Field
from typing import Literal, Optional, Type, Any
from datetime import datetime
from enum import Enum
from dataclasses import dataclass, field
import hashlib
import json
from typesafe_context import (
    TypeSafeAgent,
    TypeSafeClient,
    Workflow,
    Step,
    MemoryStore,
    ContextFSMemory,
    analyze_prompt,
    diagnose_failure,
    PromptAnalysis,
)


# --- 1. Enterprise Type Registry ---
# Centralized governance of all AI interaction types

class TypeRegistry:
    """
    Central registry for approved response types.

    Ensures governance: only approved types can be used in production.
    Like a protein database - only validated structures allowed.
    """

    def __init__(self):
        self._types: dict[str, Type[BaseModel]] = {}
        self._metadata: dict[str, dict] = {}

    def register(
        self,
        type_class: Type[BaseModel],
        owner: str,
        purpose: str,
        data_classification: Literal["public", "internal", "confidential", "restricted"],
        approved: bool = False,
    ) -> str:
        """Register a type with governance metadata."""
        type_id = f"{type_class.__module__}.{type_class.__name__}"

        self._types[type_id] = type_class
        self._metadata[type_id] = {
            "owner": owner,
            "purpose": purpose,
            "data_classification": data_classification,
            "approved": approved,
            "registered_at": datetime.now().isoformat(),
            "schema_hash": self._compute_schema_hash(type_class),
        }

        return type_id

    def get(self, type_id: str) -> Optional[Type[BaseModel]]:
        """Get a registered type."""
        return self._types.get(type_id)

    def is_approved(self, type_id: str) -> bool:
        """Check if type is approved for production."""
        meta = self._metadata.get(type_id, {})
        return meta.get("approved", False)

    def validate_for_production(self, type_class: Type[BaseModel]) -> bool:
        """Check if type is approved for production use."""
        type_id = f"{type_class.__module__}.{type_class.__name__}"

        if type_id not in self._types:
            raise ValueError(f"Type {type_id} is not registered")

        if not self.is_approved(type_id):
            raise ValueError(f"Type {type_id} is not approved for production")

        # Verify schema hasn't changed
        current_hash = self._compute_schema_hash(type_class)
        registered_hash = self._metadata[type_id]["schema_hash"]

        if current_hash != registered_hash:
            raise ValueError(f"Type {type_id} schema has changed since approval")

        return True

    def _compute_schema_hash(self, type_class: Type[BaseModel]) -> str:
        """Compute hash of type schema for change detection."""
        schema = type_class.model_json_schema()
        return hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()[:16]


# --- 2. Audit Trail ---
# Complete traceability for compliance

@dataclass
class AuditEntry:
    """Single audit log entry."""
    timestamp: datetime
    tenant_id: str
    user_id: str
    action: str
    type_id: str
    prompt_hash: str
    response_hash: Optional[str]
    success: bool
    duration_ms: float
    cost_estimate: float
    metadata: dict = field(default_factory=dict)


class AuditLog:
    """
    Audit trail for all AI interactions.

    Required for:
    - Compliance (SOC2, GDPR, HIPAA)
    - Cost tracking
    - Usage analytics
    - Incident investigation
    """

    def __init__(self, storage_backend: Optional[Any] = None):
        self._entries: list[AuditEntry] = []
        self._storage = storage_backend

    def log(
        self,
        tenant_id: str,
        user_id: str,
        action: str,
        type_id: str,
        prompt: str,
        response: Optional[str],
        success: bool,
        duration_ms: float,
        cost_estimate: float,
        metadata: Optional[dict] = None,
    ) -> AuditEntry:
        """Log an AI interaction."""
        entry = AuditEntry(
            timestamp=datetime.now(),
            tenant_id=tenant_id,
            user_id=user_id,
            action=action,
            type_id=type_id,
            prompt_hash=hashlib.sha256(prompt.encode()).hexdigest()[:16],
            response_hash=hashlib.sha256(response.encode()).hexdigest()[:16] if response else None,
            success=success,
            duration_ms=duration_ms,
            cost_estimate=cost_estimate,
            metadata=metadata or {},
        )

        self._entries.append(entry)

        if self._storage:
            self._storage.save(entry)

        return entry

    def query(
        self,
        tenant_id: Optional[str] = None,
        user_id: Optional[str] = None,
        action: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> list[AuditEntry]:
        """Query audit log with filters."""
        results = self._entries

        if tenant_id:
            results = [e for e in results if e.tenant_id == tenant_id]
        if user_id:
            results = [e for e in results if e.user_id == user_id]
        if action:
            results = [e for e in results if e.action == action]
        if start_time:
            results = [e for e in results if e.timestamp >= start_time]
        if end_time:
            results = [e for e in results if e.timestamp <= end_time]

        return results

    def get_cost_by_tenant(self, start_time: Optional[datetime] = None) -> dict[str, float]:
        """Get total cost by tenant."""
        entries = self.query(start_time=start_time)
        costs: dict[str, float] = {}
        for entry in entries:
            costs[entry.tenant_id] = costs.get(entry.tenant_id, 0) + entry.cost_estimate
        return costs


# --- 3. Multi-Tenant Memory ---
# Isolated context per tenant

class TenantMemory:
    """
    Multi-tenant memory with isolation.

    Each tenant's context is completely isolated.
    Like separate protein expression systems.
    """

    def __init__(self, base_memory_factory=ContextFSMemory):
        self._memories: dict[str, MemoryStore] = {}
        self._factory = base_memory_factory

    def get_memory(self, tenant_id: str) -> MemoryStore:
        """Get or create memory for tenant."""
        if tenant_id not in self._memories:
            self._memories[tenant_id] = self._factory(
                project_id=f"tenant-{tenant_id}"
            )
        return self._memories[tenant_id]

    def clear_tenant(self, tenant_id: str) -> None:
        """Clear all memory for a tenant (GDPR right to erasure)."""
        if tenant_id in self._memories:
            # Clear the memory store
            memory = self._memories[tenant_id]
            if hasattr(memory, 'clear'):
                memory.clear()
            del self._memories[tenant_id]


# --- 4. Enterprise Agent with Governance ---

class EnterpriseAgent:
    """
    Enterprise-grade agent wrapper with governance.

    Provides:
    - Type validation against registry
    - Audit logging
    - Multi-tenant memory
    - Rate limiting
    - Cost tracking
    """

    def __init__(
        self,
        tenant_id: str,
        user_id: str,
        registry: TypeRegistry,
        audit: AuditLog,
        tenant_memory: TenantMemory,
        client: Optional[TypeSafeClient] = None,
    ):
        self.tenant_id = tenant_id
        self.user_id = user_id
        self.registry = registry
        self.audit = audit
        self.memory = tenant_memory.get_memory(tenant_id)

        self._client = client or TypeSafeClient(
            provider="anthropic",
            model="claude-sonnet-4-20250514",
        )

        self._agent = TypeSafeAgent(
            name=f"enterprise-{tenant_id}",
            client=self._client,
        )

    def run(
        self,
        task: str,
        response_type: Type[BaseModel],
        use_context: bool = True,
    ) -> BaseModel:
        """
        Run task with full enterprise governance.
        """
        import time
        start = time.time()

        # Validate type is approved
        self.registry.validate_for_production(response_type)
        type_id = f"{response_type.__module__}.{response_type.__name__}"

        # Pre-check prompt quality
        analysis = analyze_prompt(task, response_type)
        if analysis.score.value < 5:
            raise ValueError(
                f"Prompt quality too low ({analysis.score.value}/10): {analysis.issues}"
            )

        # Get tenant context
        context = None
        if use_context:
            context = self.memory.get_context_for_task(task)

        # Execute
        try:
            result = self._agent.run(
                task=task,
                response_type=response_type,
                context=context,
            )

            duration = (time.time() - start) * 1000

            # Log success
            self.audit.log(
                tenant_id=self.tenant_id,
                user_id=self.user_id,
                action="inference",
                type_id=type_id,
                prompt=task,
                response=result.model_dump_json(),
                success=True,
                duration_ms=duration,
                cost_estimate=self._estimate_cost(task, result.model_dump_json()),
            )

            # Save to tenant memory
            self.memory.save_result(result)

            return result

        except Exception as e:
            duration = (time.time() - start) * 1000

            # Log failure
            self.audit.log(
                tenant_id=self.tenant_id,
                user_id=self.user_id,
                action="inference",
                type_id=type_id,
                prompt=task,
                response=None,
                success=False,
                duration_ms=duration,
                cost_estimate=self._estimate_cost(task, ""),
                metadata={"error": str(e)},
            )

            # Diagnose failure
            diagnosis = diagnose_failure(task, None, response_type, e)

            raise RuntimeError(
                f"Inference failed: {diagnosis.failure_type.value}. "
                f"Suggestions: {diagnosis.suggestions}"
            ) from e

    def _estimate_cost(self, prompt: str, response: str) -> float:
        """Estimate API cost (simplified)."""
        input_tokens = len(prompt.split()) * 1.3
        output_tokens = len(response.split()) * 1.3
        # Claude pricing approximation
        return (input_tokens * 0.003 + output_tokens * 0.015) / 1000


# --- 5. A/B Testing for Prompts ---
# Data-driven prompt optimization

@dataclass
class PromptVariant:
    """A prompt variant for A/B testing."""
    id: str
    template: str
    weight: float = 1.0


class PromptExperiment:
    """
    A/B testing framework for prompts.

    Test different prompt formulations to optimize:
    - Response quality
    - Latency
    - Cost
    - Type safety scores
    """

    def __init__(self, experiment_id: str, variants: list[PromptVariant]):
        self.experiment_id = experiment_id
        self.variants = variants
        self._results: dict[str, list[dict]] = {v.id: [] for v in variants}

    def select_variant(self) -> PromptVariant:
        """Select a variant (weighted random or multi-armed bandit)."""
        import random
        total_weight = sum(v.weight for v in self.variants)
        r = random.uniform(0, total_weight)
        cumulative = 0
        for variant in self.variants:
            cumulative += variant.weight
            if r <= cumulative:
                return variant
        return self.variants[-1]

    def record_result(
        self,
        variant_id: str,
        success: bool,
        quality_score: float,
        latency_ms: float,
        cost: float,
    ) -> None:
        """Record experiment result."""
        self._results[variant_id].append({
            "success": success,
            "quality": quality_score,
            "latency": latency_ms,
            "cost": cost,
            "timestamp": datetime.now().isoformat(),
        })

    def get_stats(self) -> dict:
        """Get experiment statistics."""
        stats = {}
        for variant_id, results in self._results.items():
            if not results:
                continue

            successes = [r for r in results if r["success"]]
            stats[variant_id] = {
                "total": len(results),
                "success_rate": len(successes) / len(results),
                "avg_quality": sum(r["quality"] for r in results) / len(results),
                "avg_latency": sum(r["latency"] for r in results) / len(results),
                "avg_cost": sum(r["cost"] for r in results) / len(results),
            }

        return stats


# --- 6. Enterprise Platform Example ---

# Define enterprise types
class ComplianceReport(BaseModel):
    """Compliance check result."""
    compliant: bool
    findings: list[str]
    risk_level: Literal["low", "medium", "high", "critical"]
    recommendations: list[str]
    next_review_date: str


class ContractAnalysis(BaseModel):
    """Contract analysis result."""
    parties: list[str]
    key_terms: list[str]
    obligations: list[str]
    risks: list[str]
    expiration: Optional[str]
    renewal_terms: Optional[str]


def example_enterprise_platform():
    """Complete enterprise platform example."""

    # Initialize platform components
    registry = TypeRegistry()
    audit = AuditLog()
    tenant_memory = TenantMemory()

    # Register and approve types
    registry.register(
        ComplianceReport,
        owner="legal-team",
        purpose="Automated compliance checking",
        data_classification="confidential",
        approved=True,
    )

    registry.register(
        ContractAnalysis,
        owner="legal-team",
        purpose="Contract review automation",
        data_classification="restricted",
        approved=True,
    )

    # Create enterprise agent for a tenant
    agent = EnterpriseAgent(
        tenant_id="acme-corp",
        user_id="legal-bot-1",
        registry=registry,
        audit=audit,
        tenant_memory=tenant_memory,
    )

    # Run compliance check
    result = agent.run(
        task="""Review this policy for GDPR compliance:
        "We collect user emails and share them with marketing partners
        without explicit consent. Data is stored indefinitely."
        """,
        response_type=ComplianceReport,
    )

    print(f"Compliant: {result.compliant}")
    print(f"Risk Level: {result.risk_level}")
    print(f"Findings: {result.findings}")

    # Check audit log
    entries = audit.query(tenant_id="acme-corp")
    print(f"\nAudit entries: {len(entries)}")

    # Check costs
    costs = audit.get_cost_by_tenant()
    print(f"Costs by tenant: {costs}")


def example_ab_testing():
    """Example of prompt A/B testing."""

    # Define experiment
    experiment = PromptExperiment(
        experiment_id="compliance-prompt-v1",
        variants=[
            PromptVariant(
                id="formal",
                template="Conduct a formal compliance review of: {doc}",
                weight=1.0,
            ),
            PromptVariant(
                id="casual",
                template="Check if this follows the rules: {doc}",
                weight=1.0,
            ),
            PromptVariant(
                id="structured",
                template="""Review for compliance:
                Document: {doc}
                Regulations: GDPR, SOC2
                Output: Findings and recommendations""",
                weight=2.0,  # Higher weight = more traffic
            ),
        ],
    )

    # Run experiment iterations
    for i in range(10):
        variant = experiment.select_variant()
        # In reality, run the agent with this variant
        # Here we simulate results
        experiment.record_result(
            variant_id=variant.id,
            success=True,
            quality_score=7.5 + (0.5 if variant.id == "structured" else 0),
            latency_ms=1200,
            cost=0.02,
        )

    # Get results
    stats = experiment.get_stats()
    print("Experiment Results:")
    for variant_id, s in stats.items():
        print(f"  {variant_id}: quality={s['avg_quality']:.2f}, success={s['success_rate']:.0%}")


if __name__ == "__main__":
    print("=== Enterprise Platform Examples ===\n")

    print("1. Enterprise governance example:")
    example_enterprise_platform()

    print("\n2. A/B testing example:")
    example_ab_testing()
