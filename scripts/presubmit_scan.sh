#!/usr/bin/env bash
# Fails (exit 1) if tracked/staged files contain secrets or case data. Run before every push.
set -u
fail=0
files=$(git ls-files --cached --others --exclude-standard)
# 1) key patterns (OpenAI/OpenRouter/Anthropic/GitHub/AWS/generic)
if echo "$files" | xargs -r grep -nEI \
   -e 'sk-(or-v1-|ant-|proj-)?[A-Za-z0-9_-]{20,}' -e 'ghp_[A-Za-z0-9]{30,}' -e 'AKIA[0-9A-Z]{16}' \
   -e '(api[_-]?key|secret|token)["'"'"' ]*[:=] *["'"'"'][A-Za-z0-9_\-]{16,}' 2>/dev/null; then
  echo "SECRET-LIKE STRING FOUND"; fail=1; fi
# 2) forbidden files
if echo "$files" | grep -v '\.env\.example$' | grep -vE '^engines/main_branch[^/]*/tests/data/gauntlet\.csv$' | grep -nE '(^|/)\.env($|\.)|\.joblib$|\.pkl$|(^|/)(data|runs|output)/|train\.csv|test_features\.csv'; then
  echo "FORBIDDEN FILE TRACKED"; fail=1; fi
# 3) large files (> 1 MB)
for f in $files; do [ -f "$f" ] && [ "$(wc -c < "$f")" -gt 1048576 ] && { echo "LARGE FILE: $f"; fail=1; }; done
[ $fail -eq 0 ] && echo "presubmit scan: clean"
exit $fail
