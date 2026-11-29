"""Unified model router with capability awareness and local/cloud fallbacks."""

from __future__ import annotations

from azerox.config.models import AgentRole, AzeroxConfig
from azerox.providers.base import BaseProvider, ProviderError
from azerox.providers.registry import ProviderRegistry
from azerox.routing.policies import RouteDecision, RoutingRequest

# Role-to-provider affinity order when multiple cloud API keys are configured.
_ROLE_PROVIDER_AFFINITY: dict[str, tuple[str, ...]] = {
    AgentRole.ENGINEER.value: ("anthropic", "openai", "gemini", "openrouter"),
    AgentRole.DEBUGGER.value: ("anthropic", "openai", "gemini", "openrouter"),
    AgentRole.RESEARCHER.value: ("gemini", "openrouter", "openai", "anthropic"),
    AgentRole.DOCS.value: ("gemini", "anthropic", "openai", "openrouter"),
    AgentRole.REVIEWER.value: ("openai", "anthropic", "gemini", "openrouter"),
    AgentRole.SECURITY.value: ("anthropic", "gemini", "openai", "openrouter"),
    AgentRole.TESTER.value: ("openai", "gemini", "anthropic", "openrouter"),
    AgentRole.DEVOPS.value: ("openai", "openrouter", "gemini", "anthropic"),
    AgentRole.ANALYZER.value: ("gemini", "anthropic", "openai", "openrouter"),
    AgentRole.DATA.value: ("openai", "gemini", "anthropic", "openrouter"),
    AgentRole.SYSTEM.value: ("openai", "anthropic", "gemini", "openrouter"),
    AgentRole.DESIGN.value: ("anthropic", "openai", "gemini", "openrouter"),
    AgentRole.VERIFIER.value: ("openai", "anthropic", "gemini", "openrouter"),
    AgentRole.INPUT_UNDERSTANDING.value: ("gemini", "openai", "anthropic", "openrouter"),
    AgentRole.PROMPT_ENGINEER.value: ("openai", "anthropic", "gemini", "openrouter"),
    AgentRole.INTENT_CLASSIFIER.value: ("gemini", "openai", "anthropic", "openrouter"),
    AgentRole.AGGREGATOR.value: ("openai", "anthropic", "gemini", "openrouter"),
    AgentRole.RESPONSE.value: ("openai", "anthropic", "gemini", "openrouter"),
    AgentRole.MEMORY.value: ("gemini", "openai", "anthropic", "openrouter"),
}


_GEMINI_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-2.5-flash",
    "gemini-flash-latest",
    "gemini-2.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-3-flash-preview",
    "gemini-3.1-flash-lite-preview",
    "gemini-2.0-flash",
    "gemma-3-27b-it",
)

_OPENROUTER_FREE_FALLBACK_MODELS: tuple[str, ...] = (
    "openrouter/free",
    "qwen/qwen3-coder:free",
    "google/gemma-3-27b-it:free",
    "meta-llama/llama-3.3-70b-instruct:free",
)


class ModelRouter:
    """Selects the best provider & model for an agent or task."""

    def __init__(self, config: AzeroxConfig, registry: ProviderRegistry) -> None:
        self.config = config
        self.registry = registry
        self._discovered_models_cache: dict[str, list[str]] = {}

    def configured_cloud_providers(self) -> list[str]:
        """Return names of registered cloud providers that have API keys configured."""
        ready: list[str] = []
        for name, prov in sorted(self.registry.all_providers().items()):
            if not prov.is_local and name != "openai_compatible" and self._provider_has_credentials(prov):
                ready.append(name)
        return ready

    def _select_collaborative_provider(self, role_key: str, keyed_cloud: list[str]) -> str:
        """Distribute specialized roles across multiple keyed cloud providers."""
        primary = self.config.default_provider.lower()
        pool = [primary] if primary in keyed_cloud else []
        for p in keyed_cloud:
            if p not in pool:
                pool.append(p)
        if not pool:
            return primary

        preferred = _ROLE_PROVIDER_AFFINITY.get(role_key, ())
        for cand in preferred:
            if cand in pool:
                # Ensure reviewer/security use a different provider than engineer when possible
                if role_key in (AgentRole.REVIEWER.value, AgentRole.SECURITY.value) and len(pool) >= 2:
                    eng_prov = self._select_collaborative_provider(AgentRole.ENGINEER.value, keyed_cloud)
                    if cand == eng_prov:
                        continue
                return cand

        roles = [r.value for r in AgentRole]
        idx = roles.index(role_key) if role_key in roles else 0
        return pool[idx % len(pool)]

    def select_for_work(self, role: AgentRole | str, task_hint: str = "") -> RouteDecision:
        """Auto-select the best credentialed provider & model for a given role/work."""
        role_key = role.value if hasattr(role, "value") else str(role)
        hint_lower = task_hint.lower()
        keyed_cloud = self.configured_cloud_providers()
        available: list[str] = list(keyed_cloud)
        for name, prov in sorted(self.registry.all_providers().items()):
            if name not in available and self._provider_has_credentials(prov):
                available.append(name)

        if available:
            if any(k in hint_lower for k in ("debug", "bug", "fix", "security", "audit", "refactor", "build")):
                preferred = _ROLE_PROVIDER_AFFINITY.get(AgentRole.ENGINEER.value, ()) + ("groq", "ollama")
            elif any(k in hint_lower for k in ("doc", "readme", "explain", "summarize", "research")):
                preferred = _ROLE_PROVIDER_AFFINITY.get(AgentRole.RESEARCHER.value, ()) + ("groq", "ollama")
            else:
                preferred = _ROLE_PROVIDER_AFFINITY.get(role_key, ()) + ("openai", "anthropic", "gemini", "openrouter", "groq", "ollama")

            for cand in preferred:
                if cand in available:
                    return RouteDecision(
                        provider_name=cand,
                        model=self._default_model_for(cand),
                        reason=f"auto:{role_key}",
                    )
            chosen = available[0]
            return RouteDecision(
                provider_name=chosen,
                model=self._default_model_for(chosen),
                reason=f"auto:{role_key}",
            )

        primary_prov = (self.config.fallback_provider or "ollama").lower()
        return RouteDecision(
            provider_name=primary_prov,
            model=self.config.fallback_model or self._default_model_for(primary_prov),
            reason=f"auto-fallback:{role_key}",
            is_fallback=True,
        )

    def resolve(self, request: RoutingRequest | None = None) -> RouteDecision:
        req = request or RoutingRequest()
        role_key = req.role.value if hasattr(req.role, "value") else str(req.role)
        agent_cfg = self.config.agents.get(role_key)

        # 1. Explicit agent override takes priority
        if agent_cfg and (agent_cfg.provider or agent_cfg.model):
            prov_name = (agent_cfg.provider or self.config.default_provider).lower()
            if prov_name == "auto":
                return self.select_for_work(role_key)
            raw_model = agent_cfg.model or self._default_model_for(prov_name)
            model_name = self._default_model_for(prov_name) if raw_model == "auto" else raw_model
            if self.registry.get(prov_name) is not None:
                return RouteDecision(
                    provider_name=prov_name,
                    model=model_name,
                    reason=f"agent-override:{role_key}",
                )

        primary_prov = self.config.default_provider.lower()
        primary_model = self.config.default_model

        # 1b. "auto" provider automatically selects best provider & model per task/role
        # (and collaborates across multiple keyed cloud providers when available)
        if primary_prov == "auto":
            keyed_cloud = self.configured_cloud_providers()
            if (
                self.config.multi_provider_routing
                and len(keyed_cloud) >= 2
                and role_key not in (AgentRole.ORCHESTRATOR.value, AgentRole.PLANNER.value)
            ):
                collab_prov = self._select_collaborative_provider(role_key, keyed_cloud)
                return RouteDecision(
                    provider_name=collab_prov,
                    model=self._default_model_for(collab_prov),
                    reason=f"multi-provider:{role_key}",
                )
            return self.select_for_work(role_key)

        # 2. Specific provider selected: stay strictly on that provider
        prov_obj = self.registry.get(primary_prov)
        if prov_obj is not None and self._provider_has_credentials(prov_obj):
            resolved_model = self._default_model_for(primary_prov) if primary_model == "auto" else primary_model
            return RouteDecision(
                provider_name=primary_prov,
                model=resolved_model,
                reason=f"auto-model:{primary_prov}" if primary_model == "auto" else "primary-config",
            )

        # If specific provider lacks credentials, prefer any keyed cloud provider before local fallback
        keyed_cloud = self.configured_cloud_providers()
        if keyed_cloud:
            alt_prov = self._select_collaborative_provider(role_key, keyed_cloud)
            return RouteDecision(
                provider_name=alt_prov,
                model=self._default_model_for(alt_prov),
                reason="keyed-cloud-fallback",
                is_fallback=True,
            )

        # 5. Configured fallback provider/model
        if self.config.fallback_provider:
            fb_prov = self.config.fallback_provider.lower()
            fb_model = self.config.fallback_model or self._default_model_for(fb_prov)
            if self.registry.get(fb_prov) is not None:
                return RouteDecision(
                    provider_name=fb_prov,
                    model=fb_model,
                    reason="fallback-config",
                    is_fallback=True,
                )

        return RouteDecision(
            provider_name=primary_prov,
            model=primary_model,
            reason="default",
        )

    def next_fallback(
        self,
        role: AgentRole | str,
        tried: set[tuple[str, str]],
        current_provider: str = "",
        current_model: str = "",
        *,
        skip_same_provider: bool = False,
        max_models_per_provider: int = 12,
    ) -> tuple[BaseProvider, str] | None:
        """Return the next untried credentialed (provider, model) pair for failover."""
        role_key = role.value if hasattr(role, "value") else str(role)
        cur = current_provider.lower()

        if (
            self.config.default_provider.lower() != "auto"
            and self.config.default_model.lower() != "auto"
        ):
            return None

        if cur and not skip_same_provider:
            cur_prov = self.registry.get(cur)
            tried_on_cur = sum(1 for p, _ in tried if p == cur)
            if (
                cur_prov is not None
                and self._provider_has_credentials(cur_prov)
                and tried_on_cur < max_models_per_provider
            ):
                same_prov_candidates: list[str] = []
                if cur == "gemini":
                    for gm in _GEMINI_FALLBACK_MODELS:
                        if gm not in same_prov_candidates:
                            same_prov_candidates.append(gm)
                elif cur == "openrouter":
                    for orm in _OPENROUTER_FREE_FALLBACK_MODELS:
                        if orm not in same_prov_candidates:
                            same_prov_candidates.append(orm)
                for dm in self._discovered_models_cache.get(cur, ()):
                    if dm not in same_prov_candidates:
                        same_prov_candidates.append(dm)
                for cand_model in same_prov_candidates:
                    if cand_model != current_model and (cur, cand_model) not in tried:
                        return cur_prov, cand_model

        preferred = list(_ROLE_PROVIDER_AFFINITY.get(role_key, ()))
        candidates: list[str] = []
        cloud = self.configured_cloud_providers()
        for name in preferred:
            if name in cloud and name not in candidates:
                candidates.append(name)
        for name in cloud:
            if name not in candidates:
                candidates.append(name)
        if self.config.fallback_provider:
            fb = self.config.fallback_provider.lower()
            if fb not in candidates:
                candidates.append(fb)
        for name, prov in sorted(self.registry.all_providers().items()):
            if name not in candidates and self._provider_has_credentials(prov):
                candidates.append(name)

        for alt_name in candidates:
            if alt_name == cur:
                continue
            alt_prov = self.registry.get(alt_name)
            if alt_prov is None:
                continue
            tried_on_alt = sum(1 for p, _ in tried if p == alt_name)
            if tried_on_alt >= max_models_per_provider:
                continue
            alt_models: list[str] = [self._default_model_for(alt_name)]
            if alt_name == "gemini":
                for gm in _GEMINI_FALLBACK_MODELS:
                    if gm not in alt_models:
                        alt_models.append(gm)
            for dm in self._discovered_models_cache.get(alt_name, ()):
                if dm not in alt_models:
                    alt_models.append(dm)
            for alt_model in alt_models:
                if (alt_name, alt_model) not in tried:
                    return alt_prov, alt_model
        return None

    async def next_fallback_async(
        self,
        role: AgentRole | str,
        tried: set[tuple[str, str]],
        current_provider: str = "",
        current_model: str = "",
        *,
        skip_same_provider: bool = False,
        max_models_per_provider: int = 12,
    ) -> tuple[BaseProvider, str] | None:
        """Async failover that discovers live models on the current provider before switching away."""
        if (
            self.config.default_provider.lower() != "auto"
            and self.config.default_model.lower() != "auto"
        ):
            return None
        cur = current_provider.lower()
        if cur and not skip_same_provider and cur not in self._discovered_models_cache:
            prov_obj = self.registry.get(cur)
            if prov_obj is not None and self._provider_has_credentials(prov_obj):
                try:
                    discovered = await prov_obj.list_models()
                    self._discovered_models_cache[cur] = [m.id for m in discovered if m.id]
                except Exception:
                    self._discovered_models_cache[cur] = []
        return self.next_fallback(
            role,
            tried,
            current_provider=current_provider,
            current_model=current_model,
            skip_same_provider=skip_same_provider,
            max_models_per_provider=max_models_per_provider,
        )

    def get_provider_and_model(self, request: RoutingRequest | None = None) -> tuple[BaseProvider, str, RouteDecision]:
        decision = self.resolve(request)
        provider = self.registry.get(decision.provider_name)
        if provider is None:
            raise ProviderError(decision.provider_name, f"Provider '{decision.provider_name}' is not registered or enabled.")
        return provider, decision.model, decision

    def _default_model_for(self, provider_name: str) -> str:
        key = provider_name.strip().lower()
        prov_cfg = self.config.providers.get(key)
        if key == "freellmapi":
            if prov_cfg and prov_cfg.default_model:
                return prov_cfg.default_model
            return "auto"
        if prov_cfg and prov_cfg.default_model and prov_cfg.default_model.lower() != "auto":
            return prov_cfg.default_model
        from azerox.config.models import _default_providers
        from azerox.config.secrets import CUSTOM_PROVIDER_PRESETS

        builtin = _default_providers().get(key)
        if builtin and builtin.default_model and builtin.default_model.lower() != "auto":
            return builtin.default_model
        preset = CUSTOM_PROVIDER_PRESETS.get(key)
        if preset and preset.get("default_model"):
            return preset["default_model"]
        if self.config.default_model and self.config.default_model.lower() != "auto":
            return self.config.default_model
        return self.config.fallback_model or "qwen3:4b"

    @staticmethod
    def _provider_has_credentials(provider: BaseProvider) -> bool:
        if provider.is_local:
            return True
        if provider.name == "openai_compatible":
            return True
        return bool(provider.api_key)
