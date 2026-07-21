# v0.9.8 Matplotlib legend fix

Fixes:

`TypeError: A single argument passed to legend() must be a list of labels, but found an Artist in there.`

The patcher replaces `fig.legend([Patch(...), ...], ...)` with `fig.legend(handles=handles, ...)`.
