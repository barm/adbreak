# Labels

What the labels (in the adbreak database; `dataset/<id>/labels.json` in a snapshot) mean, and how to place them. The labelling page (`adbreak label`)
writes them; `adbreak eval` and the model's training read them.

## Principle

A label says **what is on screen**, not what a viewer should do about it. Whether to skip a kind is the player's
decision, and may be a viewer's setting. The classifier's job is to say which kind each moment is.

## Kinds

Everything in reviewed time that isn't labelled is **programme**.

| Kind | `kind` | On screen | Examples |
|---|---|---|---|
| Programme | *(no label)* | The programme, with no advertising | Play, the studio, the show's scenes |
| Commercial break | `ad` | The programme is gone; advertising fills the screen | Commercials, the network's promos for its own shows, station spots and IDs ("You're watching…"), full-screen sponsor billboards ("brought to you by…" with no programme on screen) |
| Double box | `double_box` | The programme, shrunk beside or under an ad | A game in a corner box while an ad fills the rest (a squeeze-back) |
| Ad read | `ad_read` | The programme, full screen, with advertising over it or spoken over it | An announcer's "brought to you by…" after a break, a sponsor graphic or banner over play, "coming up next on…" over the programme |
| Bumper | `bumper` | The show's own short transition into or out of a break, nothing advertised | SNL's photo cards with music, a news open or "we'll be right back" card, a talk show's "welcome back" clip |
| Credits | `credits` | The show's closing credits and studio or production cards, full screen | End credits, the production company's logo card |
| Paid programming | `paid_programming` | A programme that is itself an advertisement | An infomercial |

## Deciding

Ask, for each moment: **is the programme on screen, and how much of it?**

1. Not at all, and it's advertising: **commercial break**. A promo for another show is a commercial break when it
   fills the screen, and so is an ad that keeps only the programme's ticker or a sponsor bar below it.
2. Shrunk to share the screen with an ad: **double box**.
3. Full screen, with advertising over it (graphic, banner or voice): **ad read**. A promo shown or read over the
   programme is an ad read, and so is a sponsor's logo or a "presented by" bug over it, even over a bumper shot
   of the venue or city. A tease for the network's own show presented as a segment ("happening tonight") is an ad
   read too.
4. Full screen, nothing advertised: **programme**. That includes:
   - a small sponsor logo that stays on screen through a segment (in a news ticker, a score bug, a sponsored
     segment's title or set): an ad read is a moment of advertising, not a standing credit;
   - a segment in which the hosts present products to buy (a shopping segment);
   - content a sponsor paid for that is programme itself (a "presented by" feature). The read or graphic naming
     the sponsor is an ad read.
5. The show's own transition into or out of a break, with nothing advertised: **bumper**. With a sponsor read,
   graphic or "brought to you by" over it, it's an **ad read** instead (a sponsored bumper, as sports often have),
   from its first moment.
6. The show's closing credits or studio cards, full screen: **credits**. Credits squeezed beside a promo are a
   **double box**.
7. The whole programme is an advertisement: **paid programming**.

Bumpers and credits were added after many recordings were labelled. A recording says whether it has them labelled
throughout (the **Bumpers labelled** and **Credits labelled** switches in the panel; they turn on by themselves
when you use the kind): only those teach the model what a bumper or credits look like. For commercial-break scoring
both are neither break nor programme, like a double box, and a break's edge anywhere across one counts as right.

Sponsor billboards ("coverage presented by …", a sponsor's logo filling the screen) go with what they're next to:
part of the commercial break when one is beside them (even across the programme's own sting), an **ad read**
inside the programme otherwise, such as between a show's title and its first shot.

Two things that look like advertising but are programme:

- the programme teasing its own next segment ("coming up: …");
- small corner bugs during play (an app logo, a show's name, a replay's sponsor logo). A panel, banner or lower
  third that carries a message is an ad read.

## Placing edges

- An edge goes at the cut, to the picture. Where black or silence separates programme from advertising, put the
  edge in that gap.
- An ad read starts where the advertising segment starts, not where the sponsor is first named: b-roll or a
  graphic that leads into the read (a few seconds of venue shots before "brought to you by…", say) is part of it,
  and so is any tag after it until the programme resumes.
- Kinds can touch: a break often ends straight into a double box or an ad read. Label each separately, edge to
  edge, rather than stretching one over the other.
- When a recording's labels are done, switch it to **Ready for training** (top of the labelling page). Until then
  it is neither scored nor trained on; once ready, all of it counts, so unlabelled time really means programme.
- **Exclude** stretches whose picture or sound is bad (`[` and `]` at their ends, then `X`): they are never scored
  or trained on.

## Intermissions

A game's halftime, or the break between periods, is a layer of its own: the commercials, ad reads and bumpers inside
it are labelled as usual. Drag it out on the timeline's **Game** track, or choose the stretch (`[` and `]` at its ends)
and press **H**.

- It starts when the last play is over: replays of it and a word with the coach on the way off are part of the
  intermission. Check the clock: a break with seconds left on it is a commercial break, and play comes back.
- It ends at the shot in which play restarts (the kick-off, the throw-in). The commentators back in their seats and the
  first half's numbers are still part of it.
- Studio talk, highlights (other games' too) and interviews in between are all part of it.
- A long stoppage is not one: an injury, a review, a weather delay with the broadcast still at the venue.

A show that isn't a game: switch on **Not a game**, which teaches the model that nothing in it is live play. A game
whose intermission isn't labelled yet, or that has none (volleyball, say), stays off: only recordings with one of the
two are learned from.

## Lead-ins

In a game, once the last play before a break is over, what follows is the way out to the commercials: replays, the crowd,
the sideline, the network's graphic. That stretch is a **lead-in**, another layer of its own: a bumper or an ad read inside
it is labelled as usual, and the rest of it stays programme. A player can offer to skip it; nothing skips it by itself.

- It starts when the last play is over: the whistle, or the cut away from the play. A kick is over when it is good or
  missed, a punt when the return is. A replay between two plays is the game, not a lead-in.
- It ends where the commercials (or the double box) start. Go to its start and press **P**: it runs from there to the
  next break. Or drag it out on the **Game** track, up to the break.
- Teams lining up without a snap (the clock running out, a time-out) is not a play. A challenge, a penalty or an injury
  after the last play is part of the lead-in; when a review changes the call, it starts after the decision.
- A break with no play before it has none: before the game, during the intermission, after the final whistle.
- Label every break of the game, or none: a break without one, in a game that has others, says the show runs up to it.

## Where the show starts and ends

A recording that starts before its show and keeps going after it teaches where shows start and end, so that a player can
start at the beginning and a recorder can keep recording while one is still on. One mark each per recording: go to where
the show begins and press **B**, and to where it gives way to something else and press **E**, or drag the ends of the
timeline's **Show** track there.

- A game starts when its broadcast does, not at the kick-off: its opening, the announcers' welcome and the line-ups are
  the show. The studio before it, the news and the end of the last game are not. Commercials before the show aren't it
  either: the mark goes at their end.
- The recording started with the show already on: **⇧B** says so (the mark is then 0).

- A game ends when its broadcast does, not at the final whistle: the handshakes, the interviews on the field and the
  announcers' sign-off are still the show. The postgame show from the studio, the news, the next game or the next show
  are not.
- Commercials between the show and what follows are not the show either: the mark goes at their start. When the show
  comes back after them, even only to say goodbye, it ends after that.
- The recording stopped while the show was still on: **⇧E** says so (the mark is then the recording's own end). Such a
  recording teaches what a show that hasn't ended looks like at its scheduled end.
- They need nothing else: a recording can have either mark with none of its breaks labelled.

## How each kind is used

| Kind | Break score (`adbreak eval`) | Model |
|---|---|---|
| Commercial break | What a detector must find | Its main output: picture, captions, black, silence and edges |
| Double box | Left out; a break's edge anywhere across an adjacent double box counts as right | An output of its own (scored as `model · double box`), from the picture alone |
| Ad read | Programme: marking it as break is a false positive | An output of its own (`model · ad read`), from the picture alone |
| Bumper | Left out; a break's edge anywhere across an adjacent bumper counts as right | An output of its own (`model · bumper`), from the picture alone, learned only from recordings with bumpers labelled |
| Credits | Left out, like a bumper | An output of its own (`model · credits`), likewise |
| Paid programming | Left out | Left out |

The double box, ad read, bumper and credits outputs learn from far fewer examples than commercial breaks (minutes, against hours),
so they are weak until more are labelled; every labelled one helps.

## Who placed a label

Each label, intermissions, lead-ins and the show's start and end too, records its author: `human` (a person) or `claude` (Claude labelling from the pictures, sound, captions
and the sources). The labelling page makes every label it adds, moves, splits or re-kinds a person's, and accepting a
suggestion is a person's choice too. Claude's labels show with a dashed outline until a person confirms them (**C**,
which then goes on to the next one to check) or edits them. Labels saved before authors were recorded have none.

## Format

```json
{
  "recording": { "...": "see adbreak_labels::Recording" },
  "reviewed": [{ "start": 0.0, "end": 5400.0 }],
  "breaks": [
    { "start": 812.4, "end": 1003.1, "kind": "ad", "author": "human" },
    { "start": 1003.1, "end": 1021.0, "kind": "ad_read", "author": "claude" }
  ],
  "intermissions": [{ "start": 5391.0, "end": 6229.0, "author": "claude" }],
  "lead_ins": [{ "start": 789.6, "end": 812.4, "author": "claude" }],
  "show_start": { "at": 95.2, "author": "human" },
  "show_end": { "at": 11204.5, "author": "human" }
}
```

`intermissions` is absent until someone has looked, and an empty list for a show that is not a game. `lead_ins` is
absent until someone has looked at every break. `show_start` and `show_end` are absent until someone has
looked; at 0 the show was already on when the recording started, and at the recording's duration it was still on when it
stopped.

Times are seconds from the start of the recording's media.
