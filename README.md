# Customer Churn Intelligence System: capstone presentation

Presentation for my Summer Internship-I capstone (course code 21INT59) at Bluemind Solutions Pvt. Ltd., Mysuru.

Abhishek Rai A. · USN 24SEAI003 · V Semester, AI&ML · Mysore University School of Engineering, University of Mysore
Project Guide: Dr. Santhosh Kumar K. S., Assistant Professor and HoD · Company guide: Mr. Purushotham C, Project Manager, Bluemind Solutions

Project code: https://github.com/Abhirai2006/telco-churn-intelligence-system

## What is in this repository

Two versions of the presentation, each one self-contained HTML file that works online and offline. Both follow the department template's sections.

| Address | File | What it is |
| --- | --- | --- |
| `/` | `index.html` | Version 1: the animated deck (52 slides), with every section of the department template |
| `/template` | `template/index.html` | Version 2: the department template's look (blue title bar, footer bands, Arial), with animations (43 slides) |

## Deploy on Cloudflare

`wrangler.jsonc` tells Cloudflare to serve this folder as a static site, so no build step is needed.

1. In GitHub Desktop: File, Add local repository, pick this folder, then Publish repository.
2. In the Cloudflare dashboard: Workers & Pages, Create application, Import a repository. Choose this repository.
3. Build command: leave empty.
4. Deploy command: `npx wrangler deploy` (the default).
5. Save and Deploy. Cloudflare gives you a `*.workers.dev` address. Every push to GitHub redeploys on its own.

## Presenting

Open the site in Chrome and press F for full screen.

| Key | Action |
| --- | --- |
| Right arrow, Space, click on the right | Next slide |
| Left arrow, click on the left quarter | Previous slide |
| A number, then Enter | Jump to that slide |
| P | Presenter window with speaker notes |
| N | Speaker notes on the same screen |
| R | Replay the current slide's animation |
| B | Blank screen |
| M | Sound on or off (off at the start) |
| ? | All keys |

Version 1:

* On the first slide you can grab the ID card with the mouse and throw it; it swings back on its strap.
* Slides 35 (live cutoff demo) and 40 (bad rows) open with a question for the audience. The first click shows the slide, the next one moves on.
* On the Thank you slide (49), the first click fades the details, enlarges "Thank you." and drops the ID card; the next click goes to the backup slides.
* Moving forward into a new section plays a short full-screen wipe with the section name; going back or jumping by number skips it.
* Speaker notes mark the slides you can skip if time is short.

Version 2:

* Slides 27 (live cutoff demo) and 31 (bad rows) open with a question for the audience, as in version 1.

## Credits

* Data: IBM Telco Customer Churn sample dataset.
* Fonts: DM Sans and Caveat (SIL Open Font License), Yellowtail (Apache License 2.0) in version 1; Arial and Tahoma in version 2.
* Illustrations: unDraw, from the balazser/undraw-svg-collection repository, recoloured.
