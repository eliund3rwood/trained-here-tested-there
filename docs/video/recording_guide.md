# Recording guide

Everything needed for the two videos is in this folder:

| Video | Script | Slides | Length | Save as |
|---|---|---|---|---|
| Demo (non-technical, **no code on screen**) | [demo_script.md](demo_script.md) | [demo_slides.html](demo_slides.html) (7 slides) | 3:00–5:00, aim for 4:15 | `videos/demo.mp4` |
| Technical walkthrough | [walkthrough_script.md](walkthrough_script.md) | [walkthrough_slides.html](walkthrough_slides.html) (13 slides) | 5:00–10:00, aim for 9:00 | `videos/technical_walkthrough.mp4` |

## 1. Set up (5 minutes)

1. Set the display to 1920×1080 if possible, close notifications (Focus assist on), and close
   anything personal in the browser.
2. Start the app in a terminal from the repository folder, with the environment activated:
   `python app.py`. Open <http://127.0.0.1:7860>. Click one example patch to warm the models up,
   then press **Reset stain to original**.
3. Open the slide file in the same browser (double-click it, or drag it onto the browser). Press
   **F** for full screen; arrow keys or space change slides; **Esc** leaves full screen.
4. Use a headset or earbud microphone if you have one; it sounds better than a laptop microphone.

## 2. Record

Either tool works; both are free.

- **Snipping Tool** (built into Windows 11): press **Win+Shift+R**, drag over the whole screen,
  make sure the microphone toggle is on, then press **Start**. Stop with the red button in the
  toolbar; the recording opens and can be saved as an MP4. Save it to `videos/raw/` (this folder
  is ignored by git).
- **OBS Studio** (obsproject.com) if you prefer more control: add a "Display Capture" source and
  your microphone, then **Start Recording**.

Tips: read the script at a calm pace; pauses are fine. If you stumble, pause for two seconds and
repeat the sentence: it is easy to cut. For the demo, never show the terminal or VS Code.

## 3. Trim and compress

Trim the start and end in the Windows Photos/Clipchamp editor if needed. Then compress so each file
is under 50 MB and plays on GitHub (ffmpeg is already installed). From the repository folder:

```
ffmpeg -i videos/raw/demo_raw.mp4 -c:v libx264 -crf 28 -preset slow -vf "scale=-2:1080,fps=30" -c:a aac -b:a 96k -movflags +faststart videos/demo.mp4
ffmpeg -i videos/raw/walkthrough_raw.mp4 -c:v libx264 -crf 28 -preset slow -vf "scale=-2:1080,fps=30" -c:a aac -b:a 96k -movflags +faststart videos/technical_walkthrough.mp4
```

Replace the input names with your recordings' names. If a result is above 50 MB, run it again
with `-crf 31`.

Check each file: it plays, the audio is clear, and the length is within the limits
(`ffprobe -v error -show_entries format=duration -of csv=p=0 videos/demo.mp4` prints seconds).

## 4. Add them to the repository

```
git add videos/demo.mp4 videos/technical_walkthrough.mp4
git commit -m "Add demo and technical walkthrough videos"
git push
```

The README's Video Links section already points at these two file names.
