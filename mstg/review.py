"""Local six-view crop editor. All modifications go to the pending review CSV."""

from pathlib import Path

from PIL import Image

from .crops import coords, square
from .data import digest, inside, read_csv, save_csv


def editor(root: Path, folder: Path, hidden=False):
    import tkinter as tk
    from tkinter import ttk

    from PIL import ImageTk

    path = folder / "review.csv"
    if not path.exists():
        raise ValueError("Run prepare first")
    if (folder / "approval.json").exists():
        raise ValueError("Already approved. Use a new output folder for changes.")
    rows = read_csv(path)
    if len(rows) % 6:
        raise ValueError("Incomplete review")
    win = tk.Tk()
    if hidden:
        win.withdraw()
    win.title("TFD crop review")
    canvas = tk.Canvas(win, width=1080, height=342, background="#152333", highlightthickness=0)
    canvas.pack()
    text = tk.StringVar()
    change = tk.StringVar()
    ttk.Label(win, textvariable=text).pack(pady=4)
    ttk.Label(
        win,
        text="Click the face center on the top row. Scroll there to resize. Check all six crops below.",
    ).pack()
    ttk.Label(win, textvariable=change).pack()
    controls = ttk.Frame(win)
    controls.pack(pady=10)
    first = next((i for i, r in enumerate(rows) if r["action"] == "pending"), 0)
    index = first // 6
    images = []
    refs = []

    def show():
        refs.clear()
        canvas.delete("all")
        text.set(f"Group {index + 1} of {len(rows) // 6}")
        for i, im in enumerate(images):
            r = rows[6 * index + i]
            x, y, s = coords(r)
            left = i * 180
            ratio = min(174 / im.width, 144 / im.height)
            thumb = im.resize((round(im.width * ratio), round(im.height * ratio)))
            for tile, h in [(thumb, 0), (square(im, (x, y, s), 160), 176)]:
                refs.append(ImageTk.PhotoImage(tile))
                canvas.create_image(left, h, image=refs[-1], anchor="nw")
            canvas.create_rectangle(
                left + x * ratio,
                y * ratio,
                left + (x + s) * ratio,
                (y + s) * ratio,
                outline="orange",
                width=2,
            )
            canvas.create_text(
                left + 82, 158, text=f"{15 * i} degrees   {r['action']}", fill="white"
            )

    def navigate(n):
        nonlocal index
        # Discard any uncommitted changes before switching pages. Saving a
        # different group must never persist an unreviewed box.
        if change.get() == "Unsaved changes":
            rows[index * 6 : index * 6 + 6] = read_csv(path)[index * 6 : index * 6 + 6]
            change.set("Discarded unaccepted edits on the previous page")
        index = max(0, min(len(rows) // 6 - 1, index + n))
        images.clear()
        for r in rows[index * 6 : index * 6 + 6]:
            source = inside(root, r["source_path"])
            if digest(source) != r["sha256"]:
                raise ValueError("Source changed")
            with Image.open(source) as im:
                images.append(im.convert("RGB"))
        show()

    def adjust(event):
        i = event.x // 180
        if not 0 <= i < 6 or event.y >= 144:
            return
        im = images[i]
        ratio = min(174 / im.width, 144 / im.height)
        x, y, s = coords(rows[index * 6 + i])
        if event.delta or event.num in (4, 5):
            step = 1 if event.delta > 0 or event.num == 4 else -1
            cx, cy = x + s / 2, y + s / 2
            s = min(max(im.size), max(16, round(s * (1 + 0.06 * step))))
        else:
            cx, cy = (event.x % 180) / ratio, event.y / ratio
        if not (0 <= cx < im.width and 0 <= cy < im.height):
            return
        rows[index * 6 + i].update(
            x=round(cx - s / 2), y=round(cy - s / 2), side=s, action="manual"
        )
        change.set("Unsaved changes")
        show()

    def commit(action):
        for r in rows[index * 6 : index * 6 + 6]:
            if action == "exclude" or r["action"] != "manual":
                r["action"] = action
        save_csv(path, rows)
        change.set("Saved. Close this window and run approve after all groups are reviewed.")
        navigate(1)

    for event in ("<Button-1>", "<MouseWheel>", "<Button-4>", "<Button-5>"):
        if event in ("<Button-4>", "<Button-5>") and win.tk.call("tk", "windowingsystem") != "x11":
            continue
        canvas.bind(event, adjust)
    for label, callback in [
        ("Back", lambda: navigate(-1)),
        ("Accept six and next", lambda: commit("accept")),
        ("Exclude group", lambda: commit("exclude")),
        ("Next", lambda: navigate(1)),
    ]:
        ttk.Button(controls, text=label, command=callback).pack(side="left", padx=4)
    navigate(0)
    return win
