import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# =====================================================================
# STEP 3: SEGMENTATION (text region, lines and words)   (Proposal, Step 2c)
# Goal: find where the writing is, cut the page into text lines,
#       then cut every line into words, and draw a box around each one
# Input : outputs/binarization/<photo>_3_sauvola_cleaned.png  (made by step2_binarization.py)
# Output: outputs/segmentation/
# =====================================================================

INPUT_FOLDER = "outputs/binarization"
OUTPUT_FOLDER = "outputs/segmentation"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)          # create the folder if it is missing

# Only these photos open on screen (all photos are still processed and saved)
SHOW_PHOTOS = ["p01_shadow", "p03_clean", "p05_shadow","dibco02","dibco07"]

MIN_PIECE = 20        # ink pieces smaller than 20 pixels are dots/noise -> ignored
SMOOTH = 15           # rows averaged together to smooth the projection profile
LINE_THRESHOLD = 0.06 # rows with less than 6% of the maximum ink are empty gaps
VALLEY_RATIO = 0.5    # a dip lower than half of the smaller peak beside it = gap between 2 lines
MIN_LINE = 25         # a text line is at least 25 rows high
MIN_WORD_INK = 60     # a word must contain at least 60 ink pixels
TALL_RATIO = 5        # a piece taller than 5 x the normal piece height is a page edge,
                      # margin line or signature stroke, not a word -> ignored


# ---------------------------------------------------------------------
# Functions (our own methods, like Lab 11)
# ---------------------------------------------------------------------

# LINE SEGMENTATION (CUSTOM ALGORITHM 3a) with the horizontal projection profile
def find_lines(ink):

    # a. Count the ink pixels in every ROW, then smooth with a moving average
    row_sums = np.sum(ink, axis=1).astype(np.float64)
    profile = np.convolve(row_sums, np.ones(SMOOTH) / SMOOTH, mode='same')

    # b. First cut: rows below 6% of the maximum are empty gaps -> text bands
    is_text = profile > LINE_THRESHOLD * profile.max()
    bands = []
    start = None
    for y in range(len(is_text)):
        if is_text[y] and start is None:              # gap -> text : a band starts
            start = y
        elif not is_text[y] and start is not None:    # text -> gap : the band ends
            bands.append((start, y))
            start = None
    if start is not None:
        bands.append((start, len(is_text)))

    # c. Second cut (VALLEYS): two lines that touch make ONE band, but the profile
    #    still dips between them. Find the lowest row inside the band; if it is lower
    #    than half of the peaks on both sides, cut the band there. Repeat on each half.
    lines = []
    to_check = list(bands)
    while len(to_check) > 0:
        top, bottom = to_check.pop()
        if bottom - top <= 2 * MIN_LINE:              # too small to hold two lines
            lines.append((top, bottom))
            continue
        inside = profile[top + MIN_LINE : bottom - MIN_LINE]
        cut = top + MIN_LINE + int(np.argmin(inside))  # lowest row in the middle part
        left_peak = profile[top:cut].max()
        right_peak = profile[cut:bottom].max()
        if profile[cut] < VALLEY_RATIO * min(left_peak, right_peak):
            to_check.append((top, cut))               # deep valley -> split in two
            to_check.append((cut, bottom))
        else:
            lines.append((top, bottom))               # no deep valley -> one line

    lines.sort()                                      # top of the page first
    lines = [(t, b) for (t, b) in lines if b - t >= MIN_LINE // 2]   # drop thin slivers
    return lines, profile


# WORD SEGMENTATION (CUSTOM ALGORITHM 3b): give every ink piece to a line,
# then join the pieces of one line sideways (dilation) so each blob = one word
def find_words(stats, centres, lines):
    words = []
    line_boxes = []
    for (top, bottom) in lines:

        # a. Pieces whose CENTRE is inside this line belong to it. The whole piece is
        #    kept, so tall letters (like Rx or 'g') are not cut by the line border.
        members = [i for i in range(len(stats)) if top <= centres[i] < bottom]
        if len(members) == 0:
            continue
        x0 = min(stats[i][0] for i in members)
        y0 = min(stats[i][1] for i in members)
        x1 = max(stats[i][0] + stats[i][2] for i in members)
        y1 = max(stats[i][1] + stats[i][3] for i in members)
        line_boxes.append((x0, y0, x1, y1))

        # b. Draw only this line's pieces on an empty canvas
        canvas = np.zeros((y1 - y0, x1 - x0), np.uint8)
        for i in members:
            x, y, w, h = stats[i][0], stats[i][1], stats[i][2], stats[i][3]
            canvas[y - y0 : y + h - y0, x - x0 : x + w - x0] |= labels_img[y:y + h, x:x + w] == piece_ids[i]

        # c. Dilate (grow) SIDEWAYS: letters of one word join, the bigger word gap stays empty.
        #    Kernel width grows with the line height (big writing = big gaps).
        kernel_w = max(7, int(0.35 * (bottom - top)))
        joined = cv2.dilate(canvas, np.ones((1, kernel_w), np.uint8))

        # d. Every blob after dilation = one word (keep it only if it has enough real ink)
        count, word_labels, word_stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
        for j in range(1, count):                     # label 0 is the background, skip it
            x, y, w, h, _ = word_stats[j]
            real_ink = np.sum(canvas[word_labels == j])
            if real_ink >= MIN_WORD_INK:
                words.append((x0 + x, y0 + y, w, h))  # move back to page coordinates
    return words, line_boxes


# ---------------------------------------------------------------------
# Main loop: segment every binarized image made by Step 2
# ---------------------------------------------------------------------
print("=== Step 3: Segmentation ===")
print("Photo           Lines   Words")

for file_name in sorted(os.listdir(INPUT_FOLDER)):

    # Only use the cleaned Sauvola images from Step 2
    if not file_name.endswith("_3_sauvola_cleaned.png"):
        continue

    photo_name = file_name.replace("_3_sauvola_cleaned.png", "")     # "p01_shadow"

    # 1. Load the black/white image and make an ink mask: ink = 1, paper = 0
    binary = cv2.imread(os.path.join(INPUT_FOLDER, file_name), 0)
    if binary is None:
        continue
    ink = (binary == 0).astype(np.uint8)

    # 2. Find the separate ink pieces (connected components) and drop tiny dots
    count, labels_img, all_stats, all_centres = cv2.connectedComponentsWithStats(ink, connectivity=8)
    piece_ids = [i for i in range(1, count) if all_stats[i, cv2.CC_STAT_AREA] >= MIN_PIECE]
    if len(piece_ids) == 0:
        print(f"{photo_name:15} no ink found")
        continue

    # Very tall pieces (page edge, margin line, long signature stroke) cross many
    # lines and hide the gaps between them, so they are left out
    normal_height = np.median([all_stats[i, cv2.CC_STAT_HEIGHT] for i in piece_ids])
    piece_ids = [i for i in piece_ids if all_stats[i, cv2.CC_STAT_HEIGHT] <= TALL_RATIO * normal_height]
    stats = [all_stats[i] for i in piece_ids]
    centres = [all_centres[i][1] for i in piece_ids]          # y of each piece's centre
    clean_ink = np.isin(labels_img, piece_ids).astype(np.uint8)

    # 3. Text region: the smallest rectangle that holds all the (cleaned) ink
    ys, xs = np.where(clean_ink == 1)
    region = (xs.min(), ys.min(), xs.max(), ys.max())

    # 4. Lines (projection profile + valleys) and 5. words (dilation + components)
    lines, profile = find_lines(clean_ink)
    words, line_boxes = find_words(stats, centres, lines)

    print(f"{photo_name:15} {len(line_boxes):5}   {len(words):5}")

    # 6. Draw the boxes on a colour copy of the page
    #    Blue = text region, green = lines, red = words  (OpenCV colours are B, G, R)
    lines_img = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    words_img = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(lines_img, (region[0], region[1]), (region[2], region[3]), (255, 0, 0), 3)
    for (x0, y0, x1, y1) in line_boxes:
        cv2.rectangle(lines_img, (x0, y0), (x1, y1), (0, 180, 0), 2)
    for (x, y, w, h) in words:
        cv2.rectangle(words_img, (x, y), (x + w, y + h), (0, 0, 255), 2)

    # 7. Save the pictures and the word boxes (x, y, width, height) for Step 4
    prefix = os.path.join(OUTPUT_FOLDER, photo_name)
    cv2.imwrite(prefix + "_1_lines.png", lines_img)
    cv2.imwrite(prefix + "_2_words.png", words_img)

    box_file = open(prefix + "_word_boxes.txt", "w")
    box_file.write("x,y,width,height\n")
    for (x, y, w, h) in words:
        box_file.write(f"{x},{y},{w},{h}\n")
    box_file.close()

    # 8. Show the steps side by side
    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.imshow(binary, cmap='gray')
    plt.title("1. Input (Step 2 result)", fontsize=9)
    plt.axis('off')

    # The projection profile drawn sideways, so each row lines up with the page;
    # the green dashes show where the lines were cut
    plt.subplot(2, 2, 2)
    plt.plot(profile, np.arange(len(profile)))
    plt.axvline(LINE_THRESHOLD * profile.max(), color='r', linestyle='--')
    for (top, bottom) in lines:
        plt.axhline(top, color='g', linewidth=0.8)
    plt.gca().invert_yaxis()                          # row 0 at the top
    plt.title("2. Projection profile (ink per row) + line cuts", fontsize=9)
    plt.xlabel("ink pixels")

    plt.subplot(2, 2, 3)
    plt.imshow(cv2.cvtColor(lines_img, cv2.COLOR_BGR2RGB))   # matplotlib wants R, G, B
    plt.title(f"3. Text region (blue) + {len(line_boxes)} lines (green)", fontsize=9)
    plt.axis('off')

    plt.subplot(2, 2, 4)
    plt.imshow(cv2.cvtColor(words_img, cv2.COLOR_BGR2RGB))
    plt.title(f"4. {len(words)} words (red)", fontsize=9)
    plt.axis('off')

    plt.suptitle(photo_name)
    plt.tight_layout()
    plt.savefig(prefix + "_segmentation_steps.png", dpi=130)

    if photo_name in SHOW_PHOTOS:
        plt.show()          # open the window only for the chosen photos
    else:
        plt.close()         # do not open, just close (the figure is already saved)

print("\nAll results saved in:", OUTPUT_FOLDER)