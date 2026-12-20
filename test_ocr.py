import easyocr
import cv2

img = cv2.imread(r'D:\medication-ai-service\rename.jpeg')

img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

reader = easyocr.Reader(['en'], gpu=False)

try:
    result = reader.readtext(gray, detail=0)
    for line in result:
        print(line)
except Exception as e:
    print("error:", e)