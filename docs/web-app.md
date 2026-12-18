# Web app: keyboard map and accessibility

Every screen of `./slop serve` works with the keyboard alone, and with a screen reader. This page
lists the keys, what assistive technology gets on each screen, and how the accessibility audit
runs.

## Keyboard map

Everywhere:

| Key | What it does |
|---|---|
| <kbd>Tab</kbd> / <kbd>Shift</kbd>+<kbd>Tab</kbd> | Next / previous control. The focused control always has a visible ring (blue on the page, yellow on the dark navigation rail) |
| <kbd>Tab</kbd> on a fresh page, then <kbd>Enter</kbd> | "Skip to content": the first stop on every page, jumps past the navigation rail to the screen itself |
| <kbd>Enter</kbd> / <kbd>Space</kbd> | Activate the focused link, button, chip or disclosure ("Model answer", "Grader notes", a case in a report) |
| <kbd>Escape</kbd> | Close the open citation source and return to its chip; hide a chart tooltip |

Per screen:

| Screen | Key | What it does |
|---|---|---|
| Study | (none) | The question box has focus when the page opens |
| Study | <kbd>Enter</kbd> | Ask. <kbd>Shift</kbd>+<kbd>Enter</kbd> adds a line |
| Study | <kbd>Alt</kbd>+<kbd>1</kbd> to <kbd>Alt</kbd>+<kbd>5</kbd> | Pick the engine (the number on each chip). Outside a text box the digit alone works too |
| Study | <kbd>Left</kbd> / <kbd>Right</kbd> on an engine chip | Move between engines (they are a radio group) |
| Study | <kbd>Enter</kbd> on a citation chip | Show the cited chunk with the quote highlighted; <kbd>Escape</kbd> closes it |
| Study | <kbd>Left</kbd> / <kbd>Right</kbd>, <kbd>Home</kbd> / <kbd>End</kbd> in the inspector tabs | Switch between Chunks, Guardrails, Steps and Usage. The tab list is one <kbd>Tab</kbd> stop; the next <kbd>Tab</kbd> goes into the open panel |
| Compare | <kbd>Enter</kbd> | Run the question through the ticked engines; <kbd>Space</kbd> on an engine chip ticks or unticks it |
| Screener | <kbd>Ctrl</kbd>+<kbd>Enter</kbd> | Submit the answer (<kbd>Enter</kbd> alone adds a line). The answer box has focus when a question is waiting; after submitting, focus moves to the grading progress |
| Screener | <kbd>Enter</kbd> on a citation chip | Show the docs behind a rubric point; <kbd>Escape</kbd> closes it |
| Curriculum and lab pages | <kbd>Enter</kbd> on Not started / Attempted / Done | Set the lab's status. The list updates in place and the focus stays on the button you pressed |
| Experiments | <kbd>Tab</kbd> onto a chart point | Highlights that run in every chart of the card and in the table, with its reading in a tooltip; <kbd>Enter</kbd> opens the run, <kbd>Escape</kbd> hides the tooltip |
| Evals, System, Experiments | <kbd>Tab</kbd> onto a wide table | Tables wider than their card become a focusable, named region; scroll it with the arrow keys |

## What a screen reader gets

- **Landmarks and headings.** Each page has one `h1`, headings never skip a level, the rail is
  a labelled navigation landmark and the screen itself is `main`. Screener question cards and
  grades have headings ("Question 2 of 3", "Grade") that are read but not drawn.
- **Engine chips.** A radio group (Study) or a checkbox group (Compare) with a legend; each
  engine's one-line description is its accessible description, and the Study chips announce
  their <kbd>Alt</kbd>+number shortcut.
- **Citation chips and sources.** Each chip is a button named "Source N" that reports whether
  its source is expanded and which region it controls. The source card is a region named
  "Source N".
- **The model queue.** The badge at the bottom of the rail ("Model idle", "Model busy: ... N
  waiting") is a status region named "Model queue". It is polled every few seconds but only
  replaced when it changes, so it is announced once per change.
- **Job progress and results.** The Study result area, the Compare grid and the Screener column
  are polite live regions: progress lines, finished columns and the grade are read as they
  arrive.
- **Status badges and highlights.** Badges carry their state as text (answered, refused,
  blocked, pass, warn, block). Values that are only coloured on screen get a spoken word too:
  "(best)", "(fewest)", "(fastest)", "(regressed)", "(improved)", a failed check is read as
  "failed: citations_valid", and a repeated engine step as "(again)".
- **Charts.**
  - Progress by topic: the bars are decorative; each row's text has the topic, the mean score
    and the number of answers.
  - Progress over sessions: an image with a title and a description (number of sessions,
    first, last, lowest and highest score), plus "The scores as a table" right under it.
  - Experiments: each chart is a named group with a description (the newest reading and the
    baseline); grid lines and tick labels are hidden from assistive technology, every point is
    a link named with its run, value and interval, and the runs table under the charts has every
    value.
  - The VRAM budget bar (System) and the curriculum meter are images whose label states the
    numbers; the table under the VRAM bar lists every model.

## The accessibility audit

```sh
make a11y
```

`tests/e2e/test_a11y_e2e.py` starts the web app on a temporary data dir seeded with screener
sessions, eval runs and named experiments, with fake engines, a fake screener grader and canned
Ollama API answers, so it needs no model and no Ollama server. In headless Chromium it then:

- runs [axe-core](https://github.com/dequelabs/axe-core) (bundled by the `axe-playwright-python`
  dev dependency) on every screen and state: Study empty, answered and blocked; Compare empty and
  finished; the Screener list, a pending question, a graded answer and a finished session;
  Progress with a trend; Curriculum; a lab page; the Evals list, a report with a case open and a
  diff; Experiments; System; and the not-found page. The rule set is WCAG 2.2 A and AA plus axe's
  best practices, and any violation fails the test with the rule and the elements it hit;
- checks one `h1` and no skipped heading levels on each of those;
- tabs through each of them from the top and fails on any stop without a visible focus ring;
- walks the keyboard flows above: the skip link, asking and reading a citation, the inspector
  tabs, answering a screener question, setting a lab's status, and a chart point.
- with forced colours on, checks that the chosen engine and the current page still stand out.

It also runs as part of `make e2e`, whose other browser tests hold every text colour to 7:1
contrast; axe's own contrast rule runs here as well.

Automated checks catch only part of what goes wrong for real users. Before a release that
changes the UI, also go through this by hand:

- Read one Study answer and one Screener grade with a screen reader (Orca or NVDA): the
  progress lines, the answer, a citation and the grade should make sense heard in order.
- Zoom to 200% and to a 320 px wide window: nothing overlaps, nothing needs scrolling in two
  directions except the wide tables.
- Turn on forced colours (Windows contrast themes, or "Emulate CSS media feature
  forced-colors" in Chromium's DevTools rendering panel): chips, tabs and the focus ring stay
  visible.
