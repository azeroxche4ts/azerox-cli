---
name: react-nextjs
description: Build clean React and Next.js applications with strict TypeScript, modular hooks/components, App Router Server/Client boundaries, and accessibility.
---

# React & Next.js Engineering

Use this skill when building or refactoring React or Next.js frontends.

## Guidelines
1. **Component boundaries**: Keep components focused and small; separate Server Components from interactive `"use client"` components cleanly.
2. **State & effects**: Prefer derived state and custom hooks over redundant `useEffect` chains; handle loading, empty, and error states explicitly.
3. **TypeScript & A11y**: Type all props and API responses strictly (`no any`), use semantic elements (`button`, `nav`, `main`), labels, and keyboard navigation.
4. **Verify**: Run `tsc --noEmit`, ESLint, and build/test scripts after changes.
