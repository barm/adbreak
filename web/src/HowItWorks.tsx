import type { CSSProperties } from "react";
import { Stack } from "@astryxdesign/core/Stack";
import { Text } from "@astryxdesign/core/Text";
import { List, ListItem } from "@astryxdesign/core/List";

const trained = "var(--color-data-categorical-blue, var(--color-accent))";
const cell: CSSProperties = { width: 14, height: 14, borderRadius: 3 };

/** How the model is trained and scored: the installed model sees every labelled recording; each recording's score
 *  comes from a model that didn't. A grid of which recordings each model was trained on. */
export function HowItWorks({ ids, titles }: { ids: string[]; titles: Record<string, string> }) {
  const n = ids.length;
  const row = (label: string, held: number | null) => (
    <Stack key={label} direction="horizontal" gap={1} align="center">
      <Text type="supporting" color="secondary" style={{ width: 230 }}>{label}</Text>
      {ids.map((id, j) => (
        <Stack
          key={id}
          style={{ ...cell, background: j === held ? "transparent" : trained, border: j === held ? "2px solid var(--color-text-secondary)" : "none" }}
          aria-label={j === held ? `${titles[id]}: held out` : `${titles[id]}: trained on`}
        />
      ))}
    </Stack>
  );
  return (
    <Stack gap={3}>
      <List>
        <ListItem
          label="One installed model, trained on every labelled recording"
          description={`What the DVR runs, and what drafts suggestions on new recordings. It has seen all ${n}, so it can't be scored on them fairly.`}
        />
        <ListItem
          label={`${n} test models, one per recording, each trained on the other ${n - 1}`}
          description="A recording's score (F1, log loss, AUC; the model rows on its labelling page) comes from the test model that left it out: how the model does on a show it has never seen. Fixed: the same split every run, changing only when recordings or labels change."
        />
        <ListItem
          label="Five more test models, for the headline score"
          description="Every labelled recording, held out or not, is scored by a model trained on the other four fifths of the recordings (5-fold cross-validation by recording, the same folds every run). It covers every network and genre labelled; the held-out set covers a few."
        />
        <ListItem
          label="No early stopping inside a model"
          description="The trees use all their training seconds and all 300 rounds. Stopping early would check a random tenth of the seconds, which are near-copies of their neighbours, so it never stopped and only threw that tenth away."
        />
        <ListItem
          label="The learning curve repeats the test with fewer recordings"
          description="Models trained on 1, 2, … recordings (6 random sets per size, seeded), each scored on every recording it left out: how much each extra recording helps."
        />
      </List>
      <Stack gap={1}>
        <Text type="label">Which recordings each model trained on</Text>
        <Stack direction="horizontal" gap={2} align="center">
          <Stack direction="horizontal" gap={1} align="center"><Stack style={{ ...cell, background: trained }} /><Text type="supporting" color="secondary">trained on</Text></Stack>
          <Stack direction="horizontal" gap={1} align="center"><Stack style={{ ...cell, border: "2px solid var(--color-text-secondary)" }} /><Text type="supporting" color="secondary">held out (scored)</Text></Stack>
        </Stack>
        {row("Installed model", null)}
        {ids.map((id, i) => row(`Test model for ${titles[id] ?? id}`, i))}
      </Stack>
    </Stack>
  );
}
