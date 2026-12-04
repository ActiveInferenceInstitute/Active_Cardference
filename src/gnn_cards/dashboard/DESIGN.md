# Cardference dashboard design

Use the established dark felt palette, Georgia display type, system body type,
four-pixel spacing base, and existing native form controls in `web/table.css`.
Data cells use tabular numerals. Charts use the existing felt, paper, and gold
colors. A signed preference scale uses cool mint for negative values.

Layout: page-owned vertical scroll, with a centered header and tab strip above
a two-column inspector. The left rail selects a model or receipt, and the
right pane holds the matrix or results. At narrow widths the rail stacks above
the content, while wide tables scroll inside their own labeled regions.

The play rail selects a catalog game, human seat, and peer roster. Specialized
table layouts use common card, zone, and metric components. Color cards carry
a text cue in addition to their tint. Covered cards use backs or counts; a
Hanabi player’s clues remain attached to the relevant card slot. Automatic
battles and solo tables have their own controls and outcome language.

Selecting a model or receipt is the main control on each view. In the model
view, put the active tensor and its visual slice first, exact values second,
and provenance and derivation details third. In the methods view, put the
reported estimand and uncertainty beside the measured value, with receipt
provenance in a disclosure. Avoid detached metric cards and decorative motion.

Native selectors, buttons, disclosure controls, and tables provide empty,
loading, error, disabled, and keyboard-focus states. A chart gives a readable
summary and an accompanying exact table. Switching views retains the play
table and current selections.

The live-belief disclosure pairs prior and posterior bars on the same
probability scale. Display the acting human seat, update source, recommendation,
and a link to the exact model document. Use a table to expose every legal
action and the policy that scores it, including actions that share a policy.
Keep opponent traces out of the browser's table response.
