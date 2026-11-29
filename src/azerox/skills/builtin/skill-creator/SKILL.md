---
name: skill-creator
description: Create, structure, test, and improve custom AZEROX SKILL.md modules with crisp triggers and workflows.
---

# Skill Creator

Use this skill when creating a new skill or upgrading an existing `SKILL.md` module.

## Anatomy of a Great Skill
1. **Location**:
   - Global user skills: `~/.config/azerox/skills/<slug>/SKILL.md`
   - Workspace skills: `<workspace>/.azerox/skills/<slug>/SKILL.md`
2. **YAML Frontmatter**:
   - `name`: concise kebab-case identifier (matches directory name).
   - `description`: rich, keyword-accurate summary of *when* and *why* to trigger the skill (this powers automatic skill matching).
3. **Actionable Body**:
   - Clear workflow steps, preferred libraries/tools, edge-case guards, and concrete verification checks.
   - Keep instructions focused and concise so they fit cleanly in agent context.
4. **Verification**: Confirm valid YAML frontmatter and test discovery via `/skills list` or `SkillManager.match_for_goal(...)`.
