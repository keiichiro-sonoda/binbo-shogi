#!/usr/bin/env bash
# OpenAI のモデル (Codex CLI 経由) に, 読み取り専用でレビューなどを頼む (docs/agent_roles.md)。
#   tools/review/run_review.sh <依頼文のファイル> <出力のファイル> [モデル (既定 gpt-6.1-sol)] [推論の強さ (既定 high)]
# 出力の最初の行に, モデル名・推論の強さ・Codex CLI の版・リポジトリの HEAD・開始時刻を書く。最後の行に終了時刻と終了コード。
# Codex の診断出力 (ヘッダや思考の要約) は <出力>.err に残る。
set -uo pipefail
brief="$1"; out="$2"; model="${3:-gpt-6.1-sol}"; effort="${4:-high}"
repo="$(cd "$(dirname "$0")/../.." && pwd)"
[ -s "$brief" ] || { echo "依頼文がない: $brief" >&2; exit 2; }
echo "# review model=$model effort=$effort $(codex --version 2>/dev/null) head=$(git -C "$repo" rev-parse --short HEAD) start=$(date '+%F %T')" > "$out"
(cd "$repo" && codex exec -s read-only -m "$model" -c "model_reasoning_effort=\"$effort\"" - < "$brief") >> "$out" 2> "$out.err"
rc=$?
grep -q "^reasoning effort: $effort$" "$out.err" || echo "# WARNING: Codex のヘッダに推論の強さ $effort が見当たらない (.err を見る)" >> "$out"
echo "# end=$(date '+%F %T') rc=$rc" >> "$out"
exit $rc
