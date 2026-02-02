from paddleocr import PaddleOCR

ocr = PaddleOCR(use_angle_cls=True, lang='en',use_gpu=True)
result = ocr.ocr('java8.png', cls=True)

for line in result[0]:
    print(line[1][0])