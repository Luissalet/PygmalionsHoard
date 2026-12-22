# How Pygmalion looks

The look is the family's shared theme, `hoard-theme.css` (dark by default, light with `data-theme="light"`). It is copied from the shared kit: change it there, never here. The app has no palette of its own.

- **One window for the three functions.** The bar of 40 px (Training, Evaluation, Functions) is put above both halves by the shell (`pygmalion_hoard/fusion/native_response.py`, `fusion/web/module-shell.css`). Each half has its sections on the left and its work beside them.
- **Both halves share their pieces**: buttons, fields, rows, tabs, chips, tables and drawers are in `client/src/look.css`, which the two clients load after their own `index.css`. A piece both need goes there; `index.css` keeps only what one half draws (the lineage tree, the test bench).
- **Amber means one thing**: what is on, and the single main action of a screen. Bars, histograms and curves use the blue-grey of `--pg-dato`; the reference curve is in ink, dashed.
- Sections are told apart by a line or by space, not by a box around each. What can be chosen from a list is a row that lights up. A page starts with its name and its work: what it is for is in the title's tip.
- System fonts, tabular figures in anything that is compared.
