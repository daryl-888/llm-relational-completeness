# Semantic gold sets: checks against the source (8 December 2026)

The semantic gold sets come from two Claude judges (Sonnet 5.5, Opus 5.5). The 14 judge disagreements were decided
by Claude Opus 5.5 (`adjudication.csv`). Every decision, and the agreed labels below, were checked against the
source: the card text in the Scryfall snapshot, Wizards of the Coast's story pages, and the papers' arXiv abstracts.
The check is by a model reading the source, not by a person; a human audit of a random sample is still planned.

## Disagreements (adjudication.csv)

Three of the 14 decisions changed after the check:

- *An Explanation of In-context Learning as Implicit Bayesian Inference*, no -> yes: arXiv 2111.02080's abstract
  says "we generate a small-scale synthetic dataset (GINC)".
- *Break-It-Fix-It*, no -> yes: arXiv 2106.06600's abstract says "GitHub-Python, a new dataset we introduce".
- *Citizen's Arrest*, no -> yes: its flavour text ("What lurks behind the faces of those you think you can trust?")
  alludes to the sleeper agents as plainly as *Temporary Lockdown*'s ("Any one of us could be compromised"), which
  both judges counted.

*Zur, Eternal Schemer* stays no. Its card text has no reference, and Wizards' "The Legends You'll Find in Dominaria
United" (1 Sep 2022) describes Zur as a Tolarian Academy professor, with no link to Phyrexia.

## Agreed labels

**mtg-sem-phyrexia-dmu** (56 of 271 cards). A word search of each card's name, type line, rules and flavour text
(Phyrexia, compleat, glistening oil, sleeper agent, Sheoldred, Rona, invasion) matches 51 of the 56 counted cards.
The other 5 each name a Phyrexian character or event:

- *Contaminated Aquifer*: Yawgmoth.
- *Ertai's Scorn*: Ertai, who is "Phyrexian Human Wizard" on *Ertai Resurrected*.
- *The Cruelty of Gix*: Gix, a Phyrexian Praetor.
- *Territorial Maro*: the Coalition against "the invading tide".
- *Temporary Lockdown*: the sleeper agents.

One matching card is not counted: *Rona's Vortex*. *Rona, Sheoldred's Faithful* types Rona as a Human Wizard, not a
Phyrexian, and the *Rona's Vortex* card itself (rules text only, no flavour text) never refers to Phyrexia.

**mtg-sem-removal-one** (46 of 271 cards).

- Each of the 46 counted cards uses a removal word (destroy, exile, return to hand, sacrifice, damage, -X/-X, fight),
  and reading the rules confirms that each can remove a permanent an opponent controls.
- Of the 52 uncounted cards that also use such words, none removes an opponent's permanent. They sacrifice or exile
  their controller's own things, act on cards in graveyards or libraries, damage only players, or only lower power
  (-X/-0) or stop attacks.
- Two uncounted cards are borderline. *Blue Sun's Twilight* gains control of a creature. *Vraska, Betrayal's Sting*'s
  -2 turns a creature into a Treasure. The definition lists only ways of taking a permanent off the battlefield, so
  both stay out.
