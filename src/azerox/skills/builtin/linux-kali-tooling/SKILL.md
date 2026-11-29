---
name: linux-kali-tooling
description: Perform authorized Linux/Kali diagnostics, systemd service inspection, journalctl log analysis, ufw/nftables checks, and system hardening.
---

# Linux & Kali System Tooling

Use this skill for authorized Linux/Kali administration, service troubleshooting, permission auditing, and local defensive hardening.

## Guidelines
1. **Read-only diagnostics first**: Inspect `uname -a`, `systemctl status`, `journalctl -n 50`, `ss -tulpn`, `df -h`, and `free -h` before modifying config files.
2. **Safe changes**: Back up existing configs before editing `/etc` or service files, validate syntax (`nginx -t`, `sshd -t`, `systemd-analyze verify`), and confirm approval gates for privileged actions.
3. **Authorization**: Only scan or audit systems and networks the user explicitly owns or is authorized to test.
