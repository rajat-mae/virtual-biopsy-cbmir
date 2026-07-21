#!/usr/bin/env python3
from pathlib import Path
import re
import sys

TARGET = Path("scripts/visualisation/plot_b1_b2_b3_saved_hotspot_phenotype_maps.py")

def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else TARGET
    if not path.exists():
        raise SystemExit(f"[FAIL] Missing plotter script: {path}")

    text = path.read_text(encoding="utf-8")
    if "fig.legend(handles=" in text:
        print(f"[OK] Plotter already uses handles= in fig.legend: {path}")
        return

    original = text

    # Fix compact forms like:
    # fig.legend([Patch(facecolor=c,edgecolor='none',label=l) for l,c in legend.items()], loc=...)
    patterns = [
        re.compile(
            r"(?P<indent>^[ \t]*)fig\.legend\(\s*(?P<handles>\[Patch\(facecolor=c,\s*edgecolor=['\"]none['\"],\s*label=l\)\s*for\s+l\s*,\s*c\s+in\s+legend\.items\(\)\])\s*,",
            flags=re.MULTILINE,
        ),
        re.compile(
            r"(?P<indent>^[ \t]*)fig\.legend\(\s*(?P<handles>\[Patch\(facecolor=c,\s*edgecolor=['\"]none['\"],\s*label=l\)\s*for\s+l\s*,\s*c\s+in\s+used_legend_labels\.items\(\)\])\s*,",
            flags=re.MULTILINE,
        ),
    ]

    for pattern in patterns:
        m = pattern.search(text)
        if m:
            indent = m.group("indent")
            handles = m.group("handles")
            text = pattern.sub(f"{indent}handles = {handles}\n{indent}fig.legend(handles=handles,", text, count=1)
            break

    if text == original:
        # Specific fallback for the exact line in the traceback.
        bad = "fig.legend([Patch(facecolor=c,edgecolor='none',label=l) for l,c in legend.items()], loc='upper right', bbox_to_anchor=(.985,.88), title='Inferred labels', fontsize=8, title_fontsize=8)"
        if bad in text:
            leading = ""
            for line in text.splitlines():
                if bad in line:
                    leading = line[:len(line) - len(line.lstrip())]
                    break
            good = leading + "handles = [Patch(facecolor=c, edgecolor='none', label=l) for l,c in legend.items()]\n" + leading + "fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.985,.88), title='Inferred labels', fontsize=8, title_fontsize=8)"
            text = text.replace(leading + bad, good, 1)

    if text == original:
        raise SystemExit("[FAIL] Could not find buggy fig.legend([Patch(...)] call. Manually replace it with handles=.")

    backup = path.with_suffix(path.suffix + ".before_legend_fix_v098")
    backup.write_text(original, encoding="utf-8")
    path.write_text(text, encoding="utf-8")

    print(f"[OK] Patched Matplotlib legend call in: {path}")
    print(f"[OK] Backup saved: {backup}")

if __name__ == "__main__":
    main()
