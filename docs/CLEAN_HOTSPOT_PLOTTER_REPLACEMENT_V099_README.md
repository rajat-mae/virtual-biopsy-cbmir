# v0.9.9 Clean hotspot plotter replacement

This patch overwrites the broken plotter from scratch rather than trying to repair the damaged lines.

It fixes:
- literal `\n` SyntaxError,
- IndentationError,
- Matplotlib legend handle error,
- grey hotspot panels.

The new plotter draws grey PET context first and then force-paints saved top-k hotspot tiles as opaque coloured 5x5x5 blocks.
