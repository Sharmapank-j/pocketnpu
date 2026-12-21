# Android measurement and interaction rules

Chat, Models, Engine, Server and Settings share theme colors, headings, touch controls and navigation. The [device checklist](ANDROID_UI_SPECIFICATION.md) records the scope of visual testing.

| Signal | Presentation rule |
| --- | --- |
| Completed turn | Append a throughput point once per result. A timer tick may refresh current hardware data without creating generation history. |
| Memory | Use bytes for measured allocations, MiB for display. Label the configured expert budget separately. Do not add a limit to measured usage. |
| Prepared weights | Pair extra memory with setup milliseconds so the cost of faster decode is visible. |
| Heat | Label battery readings by source. Report runtime pacing events separately. A zero event count does not mean CPU clocks were constant. |
| Accelerator | Distinguish available hardware, eligibility and actual execution. Use text alongside color. |

For the next device review, use light and dark themes, enlarged font sizes and TalkBack. Require readable values at narrow widths, labeled controls, at least 48 dp touch targets and a usable reduced-motion path. These are acceptance criteria pending verification.
