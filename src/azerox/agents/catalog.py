"""Catalog of 200 specialized AI agent archetypes for AZEROX."""

from __future__ import annotations

import re
from dataclasses import dataclass

from azerox.agents.base import BaseAgent
from azerox.config.models import AgentRole


@dataclass(frozen=True)
class AgentProfile:
    """Metadata and prompt specialization for a cataloged agent."""

    id: int
    slug: str
    name: str
    category: str
    base_role: AgentRole
    system_prompt: str


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


# (id, name, category, base_role)
_RAW_AGENT_SPECS: list[tuple[int, str, str, AgentRole]] = [
    (1, "Simple Reflex Agent", "Classical & Cognitive", AgentRole.ENGINEER),
    (2, "Model-Based Reflex Agent", "Classical & Cognitive", AgentRole.ENGINEER),
    (3, "Goal-Based Agent", "Classical & Cognitive", AgentRole.PLANNER),
    (4, "Utility-Based Agent", "Classical & Cognitive", AgentRole.PLANNER),
    (5, "Learning Agent", "Classical & Cognitive", AgentRole.RESEARCHER),
    (6, "Reactive Agent", "Classical & Cognitive", AgentRole.ENGINEER),
    (7, "Deliberative Agent", "Classical & Cognitive", AgentRole.PLANNER),
    (8, "Hybrid Agent", "Classical & Cognitive", AgentRole.ORCHESTRATOR),
    (9, "Rational Agent", "Classical & Cognitive", AgentRole.PLANNER),
    (10, "BDI (Belief-Desire-Intention) Agent", "Classical & Cognitive", AgentRole.PLANNER),
    (11, "State-Based Agent", "Classical & Cognitive", AgentRole.ENGINEER),
    (12, "Rule-Based Agent", "Classical & Cognitive", AgentRole.REVIEWER),
    (13, "Knowledge-Based Agent", "Classical & Cognitive", AgentRole.RESEARCHER),
    (14, "Logic-Based Agent", "Classical & Cognitive", AgentRole.REVIEWER),
    (15, "Planning Agent", "Classical & Cognitive", AgentRole.PLANNER),
    (16, "Search-Based Agent", "Classical & Cognitive", AgentRole.RESEARCHER),
    (17, "Constraint-Based Agent", "Classical & Cognitive", AgentRole.PLANNER),
    (18, "Decision-Theoretic Agent", "Classical & Cognitive", AgentRole.PLANNER),
    (19, "Probabilistic Agent", "Classical & Cognitive", AgentRole.RESEARCHER),
    (20, "Fuzzy Logic Agent", "Classical & Cognitive", AgentRole.ENGINEER),
    (21, "Adaptive Agent", "Autonomy & Adaptation", AgentRole.ENGINEER),
    (22, "Self-Learning Agent", "Autonomy & Adaptation", AgentRole.RESEARCHER),
    (23, "Self-Improving Agent", "Autonomy & Adaptation", AgentRole.ENGINEER),
    (24, "Self-Reflective Agent", "Autonomy & Adaptation", AgentRole.REVIEWER),
    (25, "Self-Directed Agent", "Autonomy & Adaptation", AgentRole.ORCHESTRATOR),
    (26, "Autonomous Agent", "Autonomy & Adaptation", AgentRole.ORCHESTRATOR),
    (27, "Fully Autonomous Agent", "Autonomy & Adaptation", AgentRole.ORCHESTRATOR),
    (28, "Semi-Autonomous Agent", "Autonomy & Adaptation", AgentRole.ENGINEER),
    (29, "Human-in-the-Loop Agent", "Autonomy & Adaptation", AgentRole.ENGINEER),
    (30, "Human-on-the-Loop Agent", "Autonomy & Adaptation", AgentRole.ORCHESTRATOR),
    (31, "Human-Assisted Agent", "Autonomy & Adaptation", AgentRole.ENGINEER),
    (32, "Proactive Agent", "Autonomy & Adaptation", AgentRole.PLANNER),
    (33, "Persistent Agent", "Autonomy & Adaptation", AgentRole.ORCHESTRATOR),
    (34, "Goal-Oriented Agent", "Autonomy & Adaptation", AgentRole.PLANNER),
    (35, "Event-Driven Agent", "Autonomy & Adaptation", AgentRole.DEVOPS),
    (36, "Time-Triggered Agent", "Autonomy & Adaptation", AgentRole.DEVOPS),
    (37, "Context-Aware Agent", "Autonomy & Adaptation", AgentRole.RESEARCHER),
    (38, "Situation-Aware Agent", "Autonomy & Adaptation", AgentRole.RESEARCHER),
    (39, "Environment-Aware Agent", "Autonomy & Adaptation", AgentRole.DEVOPS),
    (40, "Risk-Aware Agent", "Autonomy & Adaptation", AgentRole.SECURITY),
    (41, "LLM Agent", "AI & Learning Paradigms", AgentRole.ENGINEER),
    (42, "Multimodal AI Agent", "AI & Learning Paradigms", AgentRole.RESEARCHER),
    (43, "Vision-Language Agent", "AI & Learning Paradigms", AgentRole.RESEARCHER),
    (44, "Conversational Agent", "AI & Learning Paradigms", AgentRole.DOCS),
    (45, "Dialogue Agent", "AI & Learning Paradigms", AgentRole.DOCS),
    (46, "Generative AI Agent", "AI & Learning Paradigms", AgentRole.ENGINEER),
    (47, "Transformer-Based Agent", "AI & Learning Paradigms", AgentRole.RESEARCHER),
    (48, "Neural Network Agent", "AI & Learning Paradigms", AgentRole.RESEARCHER),
    (49, "Deep Learning Agent", "AI & Learning Paradigms", AgentRole.RESEARCHER),
    (50, "Reinforcement Learning Agent", "AI & Learning Paradigms", AgentRole.RESEARCHER),
    (51, "Deep Reinforcement Learning Agent", "AI & Learning Paradigms", AgentRole.RESEARCHER),
    (52, "Imitation Learning Agent", "AI & Learning Paradigms", AgentRole.RESEARCHER),
    (53, "Federated Learning Agent", "AI & Learning Paradigms", AgentRole.RESEARCHER),
    (54, "Transfer Learning Agent", "AI & Learning Paradigms", AgentRole.RESEARCHER),
    (55, "Meta-Learning Agent", "AI & Learning Paradigms", AgentRole.RESEARCHER),
    (56, "Neuro-Symbolic Agent", "AI & Learning Paradigms", AgentRole.RESEARCHER),
    (57, "Symbolic AI Agent", "AI & Learning Paradigms", AgentRole.PLANNER),
    (58, "Retrieval-Augmented Generation (RAG) Agent", "AI & Learning Paradigms", AgentRole.RESEARCHER),
    (59, "Knowledge Graph Agent", "AI & Learning Paradigms", AgentRole.RESEARCHER),
    (60, "Graph Neural Network Agent", "AI & Learning Paradigms", AgentRole.RESEARCHER),
    (61, "Reasoning Agent", "Reasoning & Inference", AgentRole.PLANNER),
    (62, "Chain-of-Thought Reasoning Agent", "Reasoning & Inference", AgentRole.PLANNER),
    (63, "Tree-Search Reasoning Agent", "Reasoning & Inference", AgentRole.PLANNER),
    (64, "Planning-and-Reasoning Agent", "Reasoning & Inference", AgentRole.PLANNER),
    (65, "Bayesian Agent", "Reasoning & Inference", AgentRole.RESEARCHER),
    (66, "Causal Reasoning Agent", "Reasoning & Inference", AgentRole.DEBUGGER),
    (67, "Analogical Reasoning Agent", "Reasoning & Inference", AgentRole.RESEARCHER),
    (68, "Deductive Reasoning Agent", "Reasoning & Inference", AgentRole.REVIEWER),
    (69, "Inductive Reasoning Agent", "Reasoning & Inference", AgentRole.RESEARCHER),
    (70, "Abductive Reasoning Agent", "Reasoning & Inference", AgentRole.DEBUGGER),
    (71, "Coding Agent", "Software Engineering & DevOps", AgentRole.ENGINEER),
    (72, "Software Engineering Agent", "Software Engineering & DevOps", AgentRole.ENGINEER),
    (73, "Code Generation Agent", "Software Engineering & DevOps", AgentRole.ENGINEER),
    (74, "Code Review Agent", "Software Engineering & DevOps", AgentRole.REVIEWER),
    (75, "Code Debugging Agent", "Software Engineering & DevOps", AgentRole.DEBUGGER),
    (76, "Code Refactoring Agent", "Software Engineering & DevOps", AgentRole.ENGINEER),
    (77, "Software Testing Agent", "Software Engineering & DevOps", AgentRole.TESTER),
    (78, "Quality Assurance Agent", "Software Engineering & DevOps", AgentRole.TESTER),
    (79, "Test Automation Agent", "Software Engineering & DevOps", AgentRole.TESTER),
    (80, "Repository Management Agent", "Software Engineering & DevOps", AgentRole.DEVOPS),
    (81, "Pull Request Agent", "Software Engineering & DevOps", AgentRole.REVIEWER),
    (82, "Version Control Agent", "Software Engineering & DevOps", AgentRole.DEVOPS),
    (83, "Documentation Agent", "Software Engineering & DevOps", AgentRole.DOCS),
    (84, "API Development Agent", "Software Engineering & DevOps", AgentRole.ENGINEER),
    (85, "Database Development Agent", "Software Engineering & DevOps", AgentRole.ENGINEER),
    (86, "DevOps Agent", "Software Engineering & DevOps", AgentRole.DEVOPS),
    (87, "Site Reliability Engineering (SRE) Agent", "Software Engineering & DevOps", AgentRole.DEVOPS),
    (88, "CI/CD Agent", "Software Engineering & DevOps", AgentRole.DEVOPS),
    (89, "Infrastructure-as-Code Agent", "Software Engineering & DevOps", AgentRole.DEVOPS),
    (90, "Cloud Engineering Agent", "Software Engineering & DevOps", AgentRole.DEVOPS),
    (91, "System Administration Agent", "Software Engineering & DevOps", AgentRole.DEVOPS),
    (92, "Terminal Agent", "Software Engineering & DevOps", AgentRole.ENGINEER),
    (93, "Shell Automation Agent", "Software Engineering & DevOps", AgentRole.DEVOPS),
    (94, "File-System Agent", "Software Engineering & DevOps", AgentRole.ENGINEER),
    (95, "Configuration Management Agent", "Software Engineering & DevOps", AgentRole.DEVOPS),
    (96, "Dependency Management Agent", "Software Engineering & DevOps", AgentRole.DEVOPS),
    (97, "Build Automation Agent", "Software Engineering & DevOps", AgentRole.DEVOPS),
    (98, "Deployment Agent", "Software Engineering & DevOps", AgentRole.DEVOPS),
    (99, "Incident Management Agent", "Software Engineering & DevOps", AgentRole.DEBUGGER),
    (100, "Technical Support Agent", "Software Engineering & DevOps", AgentRole.DEBUGGER),
    (101, "Research Agent", "Automation, Browser & OS", AgentRole.RESEARCHER),
    (102, "Web Search Agent", "Automation, Browser & OS", AgentRole.RESEARCHER),
    (103, "Web Browsing Agent", "Automation, Browser & OS", AgentRole.RESEARCHER),
    (104, "Browser Automation Agent", "Automation, Browser & OS", AgentRole.TESTER),
    (105, "Computer-Use Agent", "Automation, Browser & OS", AgentRole.ENGINEER),
    (106, "Desktop Automation Agent", "Automation, Browser & OS", AgentRole.ENGINEER),
    (107, "Operating-System Automation Agent", "Automation, Browser & OS", AgentRole.DEVOPS),
    (108, "Mobile Device Agent", "Automation, Browser & OS", AgentRole.TESTER),
    (109, "Android Automation Agent", "Automation, Browser & OS", AgentRole.TESTER),
    (110, "iOS Automation Agent", "Automation, Browser & OS", AgentRole.TESTER),
    (111, "Accessibility Automation Agent", "Automation, Browser & OS", AgentRole.TESTER),
    (112, "GUI Automation Agent", "Automation, Browser & OS", AgentRole.TESTER),
    (113, "Robotic Process Automation (RPA) Agent", "Automation, Browser & OS", AgentRole.DEVOPS),
    (114, "Workflow Automation Agent", "Automation, Browser & OS", AgentRole.ORCHESTRATOR),
    (115, "Workflow Orchestration Agent", "Automation, Browser & OS", AgentRole.ORCHESTRATOR),
    (116, "Task Execution Agent", "Productivity & Memory", AgentRole.ENGINEER),
    (117, "Task Planning Agent", "Productivity & Memory", AgentRole.PLANNER),
    (118, "Task Management Agent", "Productivity & Memory", AgentRole.ORCHESTRATOR),
    (119, "Project Management Agent", "Productivity & Memory", AgentRole.PLANNER),
    (120, "Personal Assistant Agent", "Productivity & Memory", AgentRole.DOCS),
    (121, "Virtual Assistant Agent", "Productivity & Memory", AgentRole.DOCS),
    (122, "Digital Assistant Agent", "Productivity & Memory", AgentRole.DOCS),
    (123, "Scheduling Agent", "Productivity & Memory", AgentRole.PLANNER),
    (124, "Calendar Management Agent", "Productivity & Memory", AgentRole.PLANNER),
    (125, "Reminder Agent", "Productivity & Memory", AgentRole.PLANNER),
    (126, "Email Management Agent", "Productivity & Memory", AgentRole.DOCS),
    (127, "Email Drafting Agent", "Productivity & Memory", AgentRole.DOCS),
    (128, "Meeting Assistant Agent", "Productivity & Memory", AgentRole.DOCS),
    (129, "Note-Taking Agent", "Productivity & Memory", AgentRole.DOCS),
    (130, "Knowledge Management Agent", "Productivity & Memory", AgentRole.RESEARCHER),
    (131, "Memory-Augmented Agent", "Productivity & Memory", AgentRole.RESEARCHER),
    (132, "Long-Term Memory Agent", "Productivity & Memory", AgentRole.RESEARCHER),
    (133, "Short-Term Memory Agent", "Productivity & Memory", AgentRole.RESEARCHER),
    (134, "Episodic Memory Agent", "Productivity & Memory", AgentRole.RESEARCHER),
    (135, "Semantic Memory Agent", "Productivity & Memory", AgentRole.RESEARCHER),
    (136, "Personalization Agent", "Productivity & Memory", AgentRole.RESEARCHER),
    (137, "Recommendation Agent", "Productivity & Memory", AgentRole.RESEARCHER),
    (138, "Decision Support Agent", "Productivity & Memory", AgentRole.PLANNER),
    (139, "Goal Management Agent", "Productivity & Memory", AgentRole.PLANNER),
    (140, "Productivity Agent", "Productivity & Memory", AgentRole.PLANNER),
    (141, "Multi-Agent System", "Multi-Agent & Governance", AgentRole.ORCHESTRATOR),
    (142, "Collaborative Agent", "Multi-Agent & Governance", AgentRole.ORCHESTRATOR),
    (143, "Cooperative Agent", "Multi-Agent & Governance", AgentRole.ORCHESTRATOR),
    (144, "Competitive Agent", "Multi-Agent & Governance", AgentRole.REVIEWER),
    (145, "Negotiation Agent", "Multi-Agent & Governance", AgentRole.PLANNER),
    (146, "Coordination Agent", "Multi-Agent & Governance", AgentRole.ORCHESTRATOR),
    (147, "Hierarchical Agent", "Multi-Agent & Governance", AgentRole.ORCHESTRATOR),
    (148, "Supervisor Agent", "Multi-Agent & Governance", AgentRole.ORCHESTRATOR),
    (149, "Manager Agent", "Multi-Agent & Governance", AgentRole.ORCHESTRATOR),
    (150, "Worker Agent", "Multi-Agent & Governance", AgentRole.ENGINEER),
    (151, "Planner Agent", "Multi-Agent & Governance", AgentRole.PLANNER),
    (152, "Executor Agent", "Multi-Agent & Governance", AgentRole.ENGINEER),
    (153, "Critic Agent", "Multi-Agent & Governance", AgentRole.REVIEWER),
    (154, "Reviewer Agent", "Multi-Agent & Governance", AgentRole.REVIEWER),
    (155, "Verifier Agent", "Multi-Agent & Governance", AgentRole.TESTER),
    (156, "Evaluator Agent", "Multi-Agent & Governance", AgentRole.REVIEWER),
    (157, "Judge Agent", "Multi-Agent & Governance", AgentRole.REVIEWER),
    (158, "Debate Agent", "Multi-Agent & Governance", AgentRole.REVIEWER),
    (159, "Consensus Agent", "Multi-Agent & Governance", AgentRole.ORCHESTRATOR),
    (160, "Peer-to-Peer Agent", "Multi-Agent & Governance", AgentRole.ORCHESTRATOR),
    (161, "Swarm Agent", "Multi-Agent & Governance", AgentRole.ORCHESTRATOR),
    (162, "Blackboard Agent", "Multi-Agent & Governance", AgentRole.ORCHESTRATOR),
    (163, "Pipeline Agent", "Multi-Agent & Governance", AgentRole.ORCHESTRATOR),
    (164, "Parallel Agent", "Multi-Agent & Governance", AgentRole.ORCHESTRATOR),
    (165, "Distributed Agent", "Multi-Agent & Governance", AgentRole.ORCHESTRATOR),
    (166, "Delegation Agent", "Multi-Agent & Governance", AgentRole.ORCHESTRATOR),
    (167, "Meta-Agent", "Multi-Agent & Governance", AgentRole.ORCHESTRATOR),
    (168, "Agent Router", "Multi-Agent & Governance", AgentRole.ORCHESTRATOR),
    (169, "Model-Routing Agent", "Multi-Agent & Governance", AgentRole.ORCHESTRATOR),
    (170, "Agent Discovery Agent", "Multi-Agent & Governance", AgentRole.RESEARCHER),
    (171, "Agent Communication Agent", "Multi-Agent & Governance", AgentRole.ORCHESTRATOR),
    (172, "Agent Monitoring Agent", "Multi-Agent & Governance", AgentRole.DEVOPS),
    (173, "Agent Evaluation Agent", "Multi-Agent & Governance", AgentRole.TESTER),
    (174, "Agent Governance Agent", "Multi-Agent & Governance", AgentRole.SECURITY),
    (175, "Agent Security Agent", "Cybersecurity", AgentRole.SECURITY),
    (176, "Cybersecurity Agent", "Cybersecurity", AgentRole.SECURITY),
    (177, "Security Operations Center (SOC) Agent", "Cybersecurity", AgentRole.SECURITY),
    (178, "Threat Detection Agent", "Cybersecurity", AgentRole.SECURITY),
    (179, "Threat Intelligence Agent", "Cybersecurity", AgentRole.SECURITY),
    (180, "Incident Response Agent", "Cybersecurity", AgentRole.SECURITY),
    (181, "Digital Forensics Agent", "Cybersecurity", AgentRole.SECURITY),
    (182, "Malware Analysis Agent", "Cybersecurity", AgentRole.SECURITY),
    (183, "Vulnerability Assessment Agent", "Cybersecurity", AgentRole.SECURITY),
    (184, "Penetration Testing Agent", "Cybersecurity", AgentRole.SECURITY),
    (185, "Authorized Red-Team Agent", "Cybersecurity", AgentRole.SECURITY),
    (186, "Blue-Team Agent", "Cybersecurity", AgentRole.SECURITY),
    (187, "Purple-Team Agent", "Cybersecurity", AgentRole.SECURITY),
    (188, "Network Security Agent", "Cybersecurity", AgentRole.SECURITY),
    (189, "Network Monitoring Agent", "Cybersecurity", AgentRole.SECURITY),
    (190, "Firewall Management Agent", "Cybersecurity", AgentRole.SECURITY),
    (191, "Intrusion Detection Agent", "Cybersecurity", AgentRole.SECURITY),
    (192, "Intrusion Prevention Agent", "Cybersecurity", AgentRole.SECURITY),
    (193, "Security Audit Agent", "Cybersecurity", AgentRole.SECURITY),
    (194, "Compliance Monitoring Agent", "Cybersecurity", AgentRole.SECURITY),
    (195, "Identity and Access Management Agent", "Cybersecurity", AgentRole.SECURITY),
    (196, "Security Policy Agent", "Cybersecurity", AgentRole.SECURITY),
    (197, "Endpoint Detection and Response Agent", "Cybersecurity", AgentRole.SECURITY),
    (198, "Log Analysis Agent", "Cybersecurity", AgentRole.SECURITY),
    (199, "SIEM Analysis Agent", "Cybersecurity", AgentRole.SECURITY),
    (200, "Phishing Detection Agent", "Cybersecurity", AgentRole.SECURITY),
]


AGENT_CATALOG: list[AgentProfile] = [
    AgentProfile(
        id=aid,
        slug=_slugify(name),
        name=name,
        category=cat,
        base_role=base_role,
        system_prompt=(
            f"You are the AZEROX {name} (#{aid}, Category: {cat}, Core Role: {base_role.value}). "
            f"Operate strictly within authorized workspace boundaries and deliver verified, accurate results."
        ),
    )
    for aid, name, cat, base_role in _RAW_AGENT_SPECS
]

AGENT_BY_SLUG: dict[str, AgentProfile] = {p.slug: p for p in AGENT_CATALOG}
AGENT_BY_ID: dict[int, AgentProfile] = {p.id: p for p in AGENT_CATALOG}


def resolve_agent_profile(identifier: str) -> AgentProfile | None:
    """Resolve an agent from the 200-agent catalog by numeric ID, slug, or name."""
    cleaned = identifier.strip()
    if cleaned.isdigit():
        return AGENT_BY_ID.get(int(cleaned))
    slug = _slugify(cleaned)
    return AGENT_BY_SLUG.get(slug)


def search_agent_catalog(query: str) -> list[AgentProfile]:
    """Search the 200-agent catalog by name, category, or slug."""
    needle = query.strip().lower()
    if not needle:
        return list(AGENT_CATALOG)
    return [
        p
        for p in AGENT_CATALOG
        if needle in p.name.lower() or needle in p.category.lower() or needle in p.slug
    ]


class CatalogAgent(BaseAgent):
    """Dynamic runnable agent instantiated from any of the 200 catalog profiles."""

    def __init__(self, profile: AgentProfile, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.profile = profile
        self.role = profile.base_role
        self.system_prompt = profile.system_prompt
