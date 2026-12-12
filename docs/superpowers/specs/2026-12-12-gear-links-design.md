# Song-matched gear links (Amazon Associates) -- design

Date: 2026-12-12. Status: draft, waiting for the owner's OK.

## Why

YouTube refused the channel's monetization for reused content (appeal denied 2026-12-12). Ad money on the real-song
videos would mostly go to the record labels through Content ID anyway. The owner wants to earn from the audience
another way: Amazon Associates links in the descriptions, matched to each song ("Match each song", 2026-12-12).

## Goals

- Each video's description carries up to 5 gear links that fit that song, plus an Amazon Music Unlimited trial link.
- The links come from one list the owner keeps, each made with his Associates tag. Aim: about 100 products, so
  videos show different items ("the diversity is better than just 20", 2026-12-12); any size works.
- New uploads get them automatically; videos already on YouTube get them through the existing description updater.
- The end-of-video note mentions the paid links.

## Non-goals

- Album or songbook links for the song itself ("Hear the original"). Each needs its own product link, and Amazon's
  product search (Creators API) only opens after 10 sales in 30 days. Later.
- Prices in descriptions (Amazon allows them only through its API).
- A Settings editor for the list. The owner sends links; the file is edited for him. Add a GUI editor only if asked.

## Anti-goals

- A link the owner has not chosen. Every product is his pick (FTC: honest endorsements).
- A description without the disclosure right above the links.
- A video whose links change every time it is touched: the same song always shows the same links.

## Approaches considered

1. Random rotation from the whole list -- rejected by the owner: links unrelated to the song are rarely clicked.
2. Match by the saved genres (Rock, Folk, Country...) -- no Claude call, but genres don't say acoustic, electric or
   piano (Goodbye Yellow Brick Road is "Soft Rock" and a piano song), and 436 folders have no genres yet.
3. **Chosen:** one small Claude call per song (Sonnet, a fraction of a cent; Haiku got harmonicas wrong in a live check) asking which instrument carries the song:
   acoustic guitar, electric guitar, or piano/keys, and whether it has a harmonica. Saved in the song's
   song_info.json (`gear_group`, `harmonica`), asked once; an EASY version uses its song's. A failed call falls back
   to the general list.

## How it works

- **The list:** `~/.playalongvideoproduction/gear_links.json` -- each entry: `group`, `label`, `url`. Groups:
  `capo`, `acoustic`, `electric`, `keys`, `harmonica`, `everyone` (tuner, picks, strings, straps, stands...),
  `music_trial`.
  The owner approves the products; the links are made from each product's Amazon page address plus his tag
  (`amazon.com/dp/<id>?tag=<his tag>`), so he doesn't copy 100 links by hand.
  A URL must be an amazon.com link carrying a `tag=` (checked on load; a bad entry is skipped with a warning).
  No file, or an empty one, means no gear block anywhere (the feature is off).
- **Picking 5 for a song:** EASY CHORDS video: the capo first, labeled with its fret ("Capo (this version uses one,
  on fret 1)"). Then up to 2 from the song's instrument group, a harmonica if the song has one, then `everyone` items
  to make 5. Each pick is the product in that group used by the FEWEST songs so far, so all products get shown
  about equally. The picks are saved with the song (`gear_links_picked.json`), so a video keeps its links forever,
  even when products are added later; new products go to the songs that come after. A product removed from the list
  (no longer sold) is replaced on the next description update of the songs that had it. Then the `music_trial`
  line, if the list has one.
- **The block** (between the song description/key note and the Ko-fi line):
  `🎸 Gear for playing along, picked for this song`, then the owner's why-line (`GEAR_INTRO`, ending with Amazon's required sentence), then one
  `Label: URL` per line. Kept within YouTube's 5,000-character description limit (dropped, with a warning, if it
  would not fit).
- **New uploads:** built in `assemble_description` from the song folder, so upload, re-render and the updater all
  produce the same text.
- **Videos already on YouTube:** `scripts/update_support_description.py` re-writes each description (50 quota units
  each; about 350 videos = 2-3 days beside the uploads; it stops on quota and resumes).
- **End note:** the owner's Setting "support_overlay_text" becomes "Tips & gear links (paid) in description." when
  the links go live (videos rendered from then on; the ones already on YouTube keep their old note).
- **AI songs:** gear only (no album exists on Amazon).

## The owner's part

1. Sign up at affiliate-program.amazon.com with the YouTube channel as the site (his own details and tax info).
2. Send his Associates tag, and approve a product list (about 100, a few dozen per group). Claude researches
   well-reviewed candidates for him to check; he keeps only ones he'd stand behind.

## Risks

- Amazon reviews the account after the first 3 sales within 180 days and requires original content ("significant
  commentary, analysis, or transformation" of third-party material) -- it may judge the channel as YouTube did.
- Earnings are small at first: 3% on instruments (a $200 guitar pays $6), $3 per Amazon Music trial.

## Left to the builder

The exact Claude prompt, where the per-song pick lives in code, and test layout.
