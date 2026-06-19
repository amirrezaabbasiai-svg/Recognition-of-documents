import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("e.jpg")
if img is None:
    raise FileNotFoundError("e.jpg not found")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

max_dim = max(img.shape[:2])
if max_dim > 1080:
    resize_scale = 1080 / max_dim
    img = cv2.resize(img, None, fx=resize_scale, fy=resize_scale)
    gray = cv2.resize(gray, None, fx=resize_scale, fy=resize_scale)

kernel = np.ones((5, 5), np.uint8)
img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel, iterations=3)
mask = np.zeros(img.shape[:2], np.uint8)
bgmodel = np.zeros((1, 65), np.float64)
fgmodel = np.zeros((1, 65), np.float64)
rect = (20, 20, img.shape[1] - 20, img.shape[0] - 20)
cv2.grabCut(img, mask, rect, bgmodel, fgmodel, 5, cv2.GC_INIT_WITH_RECT)
mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
img = img * mask2[:, :, np.newaxis]

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray = cv2.GaussianBlur(gray, (11, 11), 0)
canny = cv2.Canny(gray, 100, 200)
canny = cv2.dilate(canny, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

contours, hierarchy = cv2.findContours(canny, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
page = sorted(contours, key=cv2.contourArea, reverse=True)

con = np.zeros_like(img)
for c in page:
    epsilon = 0.02 * cv2.arcLength(c, True)
    corners = cv2.approxPolyDP(c, epsilon, True)
    if len(corners) == 4:
        break

cv2.drawContours(con, [c], -1, (255, 255, 0), 3)
cv2.drawContours(con, [corners], -1, (255, 255, 0), 10)

corners = corners.reshape(4, 2)


def order_points(pts):
    rect = np.zeros((4, 2), dtype='float32')
    pts = np.array(pts, dtype='float32')
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect.astype('int').tolist()


corners = order_points(corners)
(tl, tr, br, bl) = corners

w_a = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
w_b = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
max_w = max(int(w_a), int(w_b))

h_a = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
h_b = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
max_h = max(int(h_a), int(h_b))

destination_corners = np.array([[0, 0], [max_w, 0], [max_w, max_h], [0, max_h]], dtype='float32')
homography = cv2.getPerspectiveTransform(np.float32(corners), destination_corners)
final = cv2.warpPerspective(img, homography, (max_w, max_h), flags=cv2.INTER_LINEAR)

cv2.imwrite("output.jpg", final)
cv2.imshow("Result", final)
cv2.waitKey(0)
cv2.destroyAllWindows()