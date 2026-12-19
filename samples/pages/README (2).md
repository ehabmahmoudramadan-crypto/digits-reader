# Drop new pages here

Every page in this folder is read as lines of the fixed pattern **0123456789** (one line per
number), which is the convention agreed for the extra handwriting pages.

- File name: anything, `.jpg`/`.png`. Sorted order decides the page numbering.
- Pen colour does not matter: blue ink is separated from the printed rules by colour, anything
  else goes through the grayscale pipeline.
- Rotation does not matter: each of the four orientations is tried and the one that yields the
  most 10-cell lines is used.
- No labelling is needed. To hold a page out of training:

```bash
python3 -m src.train_writer_pages --holdout-page 3
```

**page_07.jpg** was collected on 18 December after the reported run and is **not included in any reported number**. Nine rows, each row the digits 9 down to 0 left to right (the same reverse order as page_03/page_04). The photo is horizontally mirrored (the printed text at the bottom reads backwards), so flip it before harvesting.
