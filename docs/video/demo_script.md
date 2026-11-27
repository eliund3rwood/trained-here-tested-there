# Demo video script (target 4:00; allowed 3:00–5:00)

**Audience:** non-specialists. **No code on screen at any point.** Show only the slides
([`demo_slides.html`](demo_slides.html)) and the web app in a browser.

**Before recording**
1. Start the app: `python app.py` in a terminal, then open <http://127.0.0.1:7860> in the browser.
   Click once on any example patch so the models are warmed up, then press **Reset stain to
   original**. Minimise the terminal: it must not appear in the video.
2. Open `docs/video/demo_slides.html` in the same browser in a second tab and press **F** for full
   screen. Arrow keys or the space bar move between slides.
3. Speak at a relaxed pace. The script is about 575 spoken words: about 4 minutes of speech plus
   time for clicking in the app, so 4:15–4:30 in total. The time marks are targets, not hard limits.

---

## 0:00–0:35 · The problem  *(slide 1, then slide 2)*

> **[Slide 1: title]**
> Hi, I'm Eli. My project is called *Trained Here, Tested There*.
>
> **[Slide 2]**
> Hospitals are starting to use AI to help find cancer in tissue slides. Before a pathologist
> examines a lymph node from a breast-cancer patient, a model can flag the spots most likely to
> contain tumor. Those models learn from slides collected at a handful of hospitals. But they're
> then used at other hospitals, and that's where things can quietly go wrong.

## 0:35–1:15 · Why it matters  *(slides 3 and 4)*

> **[Slide 3]**
> Here's the key number. On a public benchmark built from five Dutch hospitals, the standard model
> gets 93% of tissue patches right at the hospitals it learned from, and only 70% at a hospital it
> has never seen. That drop happens with no warning: the model is just as confident as before.
>
> **[Slide 4: the grid of tissue patches]**
> Why? Look at these patches. Each row is a different hospital, and they're the same kinds of
> tissue. But every lab stains its slides with slightly different amounts of two dyes, a purple
> one and a pink one, and every scanner sees colour a little differently. A model can learn
> "this shade means cancer" instead of learning what cancer actually looks like.

## 1:15–2:45 · Live demo  *(switch to the app tab)*

> I built a web app to show this. It runs three models. The first one, which I call naive, was
> trained the ordinary way. The other two are robust: they were trained while I randomly varied
> the stain colours, so colour stops being a useful shortcut.
>
> **[Scroll the example gallery to the row labelled "Hospital 3 (training) - tumor". Click the
> first patch in that row.]**
>
> This patch comes from a hospital the models trained on, and it does contain tumor. All three
> models agree: almost 100% tumor.
>
> **[Drag the "Eosin strength (pink stain)" slider down to 0.70 and release it.]**
>
> Now I'll make the pink stain a bit weaker, the kind of difference you'd see at another lab. The
> tissue hasn't changed at all. But the naive model now says this is only about 15% likely to be
> tumor, so it would call it normal. The two robust models still say about 100%.
>
> **[Point at the coloured maps below the results.]**
>
> These maps show which part of the patch each model is relying on: brighter means hiding that
> area lowers the model's tumor score more.
>
> **[Press "Reset stain to original". Scroll the gallery to the last row, "Hospital 2 (unseen) -
> tumor", and click the fifth patch.]**
>
> And this patch is from a hospital none of the models ever saw. It is tumor. The naive model says
> 0%. The best robust model, a vision transformer, says 100%. The robust ResNet misses it too, so
> these models aren't perfect. That's why I measured them on tens of thousands of patches.

## 2:45–3:30 · What I found  *(back to slides 5 and 6)*

> **[Slide 5: the bar chart]**
> I tested on a hospital that was locked away until every decision was final, about 85,000
> patches. The naive model drops from 99% to 82%, and mostly it misses tumors, which is the
> dangerous kind of mistake. Training with stain variation brings it back to 94%, and my best model
> reaches 96%. I also re-trained the published benchmark model with just that one change: it
> reaches 94%, where the published version gets 70%.
>
> **[Slide 6]**
> To check that colour really was the problem, I recoloured tissue from one training hospital to
> look like another training hospital. The naive model changed a quarter of its answers. The
> robust models changed fewer than two in a hundred.

## 3:30–4:00 · Why it matters  *(slide 7)*

> **[Slide 7]**
> So there are two lessons for medical AI. First, always test a model on a hospital it has never
> seen, because a familiar hospital will make it look much better than it is. Second, a simple
> training change, varying the stain colour, removes most of the problem. This is a research
> demonstration, not a diagnostic tool, but it shows the kind of check every medical AI should pass
> before it moves to a new hospital. Thanks for watching.

---

**After recording:** trim any silence at the start and end, check that the length is between 3:00
and 5:00, and follow [recording_guide.md](recording_guide.md) to compress and save it as
`videos/demo.mp4`.
