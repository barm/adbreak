import { useEffect, useState } from "react";
import { Stack } from "@astryxdesign/core/Stack";
import { Table } from "@astryxdesign/core/Table";
import { Text } from "@astryxdesign/core/Text";
import { Button } from "@astryxdesign/core/Button";
import { Selector } from "@astryxdesign/core/Selector";
import { TextArea } from "@astryxdesign/core/TextArea";
import { Switch } from "@astryxdesign/core/Switch";
import { KINDS, KIND_NAME, OPTIONAL_KINDS, fmt } from "./editor/engine";
import type { Engine } from "./Review";

type Label = { start: number; end: number; kind?: string; author?: string; i: number };
const clock = (t: number) => fmt(t).replace(/\.\d$/, "");
// An edge's time, short: hours only when there are some.
const short = (t: number) => fmt(t).replace(/^0:/, "");


/** Where the show starts or ends: as marked, or how to mark it. */
function ShowEdge({ engine, which }: { engine: Engine; which: "show_start" | "show_end" }) {
  const S = engine.state();
  const mark: { at: number } | undefined = S.labels[which];
  const [verb, key, whole] = which === "show_start" ? ["start", "B", "Already on when it starts"] : ["end", "E", "Still on when it stops"];
  const atEdge = !!mark && (which === "show_start" ? mark.at < 0.5 : mark.at >= S.dur - 0.5);
  return (
    <Stack direction="horizontal" gap={2} wrap="wrap" vAlign="center">
      <Text type="supporting" color="secondary">{mark ? `Show ${verb}s` : `Where does the show ${verb}?`}</Text>
      {mark && (
        <Button label={`Jump to where the show ${verb}s`} size="sm" variant="ghost" onClick={() => engine.seekShow(which)}>
          {atEdge ? (which === "show_start" ? "already on when the recording starts" : "still on when the recording stops") : clock(mark.at)}
        </Button>
      )}
      <Button label={mark ? `Move to the playhead (${key})` : `At the playhead (${key})`} size="sm" variant="secondary" onClick={() => engine.markShow(which, "playhead")} />
      {mark ? (
        <Button label="Remove" size="sm" variant="ghost" onClick={() => engine.markShow(which, null)} />
      ) : (
        <Button label={`${whole} (⇧${key})`} size="sm" variant="secondary" onClick={() => engine.markShow(which, "all of it")} />
      )}
    </Stack>
  );
}

/** The labels as a table, the notes and the help. */
export function Panel({ engine }: { engine: Engine }) {
  const S = engine.state();
  const sel = engine.selection();
  const [notes, setNotes] = useState(S.labels.notes || "");
  useEffect(() => setNotes(S.labels.notes || ""), [S.id]);
  const data: Label[] = S.labels.breaks.map((b: Label, i: number) => ({ ...b, i }));
  const ex: Label[] = S.labels.excluded || [];
  const intermissions: Label[] = S.labels.intermissions || [];
  const leadIns: Label[] = S.labels.lead_ins || [];
  const excluded = ex.reduce((a: number, r: Label) => a + r.end - r.start, 0);
  // Reviewed time that counts: what isn't excluded.
  const overlap = (r: Label) => ex.reduce((a: number, x: Label) => a + Math.max(0, Math.min(r.end, x.end) - Math.max(r.start, x.start)), 0);
  const reviewed = S.labels.reviewed.reduce((a: number, r: Label) => a + r.end - r.start - overlap(r), 0);
  // Claude's labels that no person has confirmed or edited yet (C goes through them).
  const unchecked = data.filter((b) => b.author === "claude").length;
  const edge = (b: Label, e: "start" | "end") => (
    <Button label={`Jump to the ${e}`} size="sm" variant="ghost" onClick={() => engine.select(b.i, e)}>
      {short(b[e])}
    </Button>
  );
  return (
    <Stack gap={3}>
      <ShowEdge engine={engine} which="show_start" />
      <ShowEdge engine={engine} which="show_end" />
      <Stack gap={1}>
        <Text type="supporting" color="secondary">
          {S.labels.breaks.length} labels · {engine.readiness()}{reviewed > 0 ? ` · ${clock(reviewed)} counts` : ""}
          {excluded ? ` · ${clock(excluded)} excluded` : ""}
          {intermissions.map((x) => ` · intermission ${clock(x.start)}–${clock(x.end)}${x.author === "claude" ? " (Claude's)" : ""}`).join("")}
          {leadIns.length ? ` · ${leadIns.length} lead-ins` : ""}
          {unchecked ? ` · ${unchecked} of Claude's to check (C)` : ""}
        </Text>
        <Table
          data={data}
          idKey="i"
          density="compact"
          hasHover
          columns={[
            { key: "start", header: "Start", renderCell: (b: Label) => edge(b, "start") },
            { key: "end", header: "End", renderCell: (b: Label) => edge(b, "end") },
            {
              key: "len", header: "Length", align: "end" as const,
              renderCell: (b: Label) => (
                <Button label="Frame it on the timeline" size="sm" variant={sel && sel.label && sel.i === b.i ? "secondary" : "ghost"} onClick={() => engine.select(b.i, undefined)}>
                  {`${Math.round(b.end - b.start)} s`}
                </Button>
              ),
            },
            {
              key: "kind", header: "Kind",
              renderCell: (b: Label) => (
                <Selector label="Kind" isLabelHidden size="sm" width={150} value={b.kind || "ad"} options={KINDS.map((k) => ({ value: k, label: KIND_NAME[k as keyof typeof KIND_NAME] }))} onChange={(k) => k && engine.setKind(b.i, k)} />
              ),
            },
            {
              key: "author", header: "By",
              renderCell: (b: Label) => (
                <Text type="supporting" color="secondary">{b.author === "claude" ? "Claude" : b.author === "human" ? "you" : ""}</Text>
              ),
            },
            { key: "del", header: "", renderCell: (b: Label) => <Button label="Delete" isIconOnly icon={<Text>✕</Text>} size="sm" variant="ghost" tooltip="Delete" onClick={() => engine.deleteBreak(b.i)} /> },
          ]}
        />
      </Stack>
      <Stack direction="horizontal" gap={4} wrap="wrap">
        {OPTIONAL_KINDS.map((k) => (
          <Switch
            key={k}
            size="sm"
            label={`${KIND_NAME[k as keyof typeof KIND_NAME][0].toUpperCase()}${KIND_NAME[k as keyof typeof KIND_NAME].slice(1)} labelled`}
            labelTooltip={`On: every ${KIND_NAME[k as keyof typeof KIND_NAME]} in this recording is labelled (none means there are none), so training can learn them from it. Turns on by itself when you use the kind.`}
            value={engine.labelsKind(k)}
            onChange={(on, e) => { engine.setLabelsKind(k, on); e.target.blur(); }}
          />
        ))}
        {intermissions.length === 0 && (
          <Switch
            size="sm"
            label="Not a game"
            labelTooltip="On: none of this recording is live play, which finding intermissions learns from. Leave it off for a game, even one without an intermission."
            value={engine.notAGame()}
            onChange={(on, e) => { engine.setNotAGame(on); e.target.blur(); }}
          />
        )}
      </Stack>
      <TextArea label="Notes" value={notes} rows={2} onChange={(v: string) => { setNotes(v); engine.setNotes(v); }} />
    </Stack>
  );
}
