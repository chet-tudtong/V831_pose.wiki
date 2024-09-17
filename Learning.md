## Week 1
### 20240701  
เรียนรู้ตัวอย่างการ deploy resnet18 to v831 จากตัวอย่าง https://wiki.sipeed.com/ai/en/deploy/v831.html#  
  
หลักการ:
   1. หาโมเดลที่มีการทำงานที่รองรับโดย v831
   2. ทดสอบโมเดลบน PC
   3. convert model to onnx model
   4. convert onnx model to ncnn model
   5. ใช้ awnn ในการ quantize ncnn model
   6. สามารถเรียกใช้ model ที่ได้จากข้อ 5 บน v831 ได้

**ข้อจำกัด:**
1. operation ใน model ต้องรองรับโดย v831 ทั้งหมด มิฉะนั้นจะไม่สามารถทำขั้นตอนที่ 5 ได้

**ปัญหาที่พบ:**
1. ในขั้นตอนที่ 4 ของตัวอย่าง จะต้องทำการ convert onnx model ให้เป็น ncnn โดยที่ต้องใช้คำสั่ง onnx2ncnn ซึ่งต้อง build เอง แต่ยังไม่เข้าใจว่าต้องทำอย่างไร 

**การแก้ปัญหา:**
1. พยายามหาวิธีการ build เพื่อให้ได้ onnx2ncnn แต่ยังไม่สำเร็จ เนื่องจากยังไม่เข้าใจวิธีการ build แต่ต่อมาก็พบว่าในขั้นตอนที่ 4 นี้นั้น อาจไม่จำเป็น เพราะในขั้นตอนที่ 5 เอกสารบอกว่า ตัวโปรแกรมที่ใช้ quantize นั้น สามารถใช้กับตัว onnx ได้เลย ไม่จำเป็นต้องแปลงให้เป็น ncnn ก่อน

### 20240702  
ลองทำการ quantize ตามขั้นตอนที่ 5  
ศึกษาการ preprocessing ของโมเดล

ข้อสงสัย:  
ในขั้นตอนที่ 5 ได้อธิบายว่าให้ใช้ mean = 123.675, norm = 0.017125  
แต่ในขั้นตอนที่ 6 ให้ใช้ mean = 127.5, norm = 0.00784313725490196

### 20240703  
ลองทำการ quantize ตามขั้นตอนที่ 5 (ต่อ)
ต้องเตรียม zip file ให้มี model, images ดังนี้
![Screenshot 2567-07-07 at 14 18 13](https://github.com/chet-tudtong/V831_pose/assets/166409813/8cc93077-5527-480d-be6c-ee9db99101f7)

เนื่องจาก resnet ถูก train ด้วย imageNet dataset แต่ต้องขอ permission ในการ download ดังนั้นจึงใช้ ข้อมูลของ coco dataset แทน

**ปัญหา**  
1. ระบบแจ้งว่าไม่พบ onnx
<img width="575" alt="Screenshot 2567-07-03 at 15 50 20" src="https://github.com/chet-tudtong/V831_pose/assets/166409813/7804f0b9-1c0b-429a-b4c5-610882836f54">

**แนวทางแก้ปัญหา**
1. หาทางแก้ปัญหาเรื่องไม่พบ onnx model (ลองแล้วยังไม่ได้)
2. หาทางเปลี่ยน onnx model ให้เป็น ncnn model แล้วทำการ quantize ด้วยเครื่องมือเดียวกัน

### 20240704  
หาทางเปลี่ยน onnx model ให้เป็น ncnn model แล้วทำการ quantize ด้วยเครื่องมือเดียวกัน
https://maixhub.com/  
工具箱->模型转换->v831

ปัญหา
1. ระบบแจ้งว่า ไม่พบ ncnn model

![Screenshot 2567-07-04 at 16 14 10](https://github.com/chet-tudtong/V831_pose/assets/166409813/43fcf84d-19f0-401c-a24f-e1f84ffcf6f6)

### 20240705  
ลองหาวิธีอื่นที่จะทำการ deploy a model ลงใน v831
1. จากขั้นตอนที่ 4 เมื่อแปลงจาก onnx ไปเป็น ncnn แล้วจะได้ ***.bin และ ***.param แต่ยังไม่สามารถ quantize ด้วย awnn ได้  ดังนั้นจะลองทำขั้นตอนที่ 6 โดยให้ ***.bin และ ***.param จากขั้นตอนที่ 4 แทน (ไม่สำเร็จ ระบบแจ้งว่า support เฉพาะ awnn model เท่านั้น


## Week 2  
### 20240708
เรียนรู้การใช้ v831 เพิ่มเติม  
1. จาก https://wiki.sipeed.com/soft/maixpy3/zh/index.html  
MaixPy3 - เป็น IDE ที่ออกแบบมาให้ใช้กับ Maix-II(v831): July 11, 2022MaixPy3 does not support Windows, MacOS, Android and other operating systems.   
เข้าใจว่าเป็นการ run MaixPy3 บน linux เช่น Raspberry pi แต่เราไม่จำเป็นต้องทำอย่างนั้น เราน่าจะ run บน v831  
ตัว v831 ที่ใช้มี MaixPy3 ลงมาให้อยู่แล้ว
สามารถใช้ jupyter บน computer เพื่อเชื่อมไปยัง v831 ได้ โดยใช้ rpyc_ikernel (แต่ยังทำไม่ได้)  

server side error:  

![Screenshot 2567-07-08 at 23 27 44](https://github.com/chet-tudtong/V831_pose/assets/166409813/827e1c7e-61de-4523-90b0-a53d0a5f378d)


client side error:  

![Screenshot 2567-07-08 at 23 27 19](https://github.com/chet-tudtong/V831_pose/assets/166409813/622dad7e-3f91-4486-8006-1ba90c1cf13c)

### 20240709  
client side error บางส่วนแก้ได้ด้วยการติดตั้ง adb ในฝั่ง client (raspberrypi: sudo apt install adb)  
ข้ามเรื่อง MaixPy3-IDE ไปก่อน  
การใช้ adb shell บน raspberrypi ต้อง eject drive ของ v831 ก่อน  
ทำความเข้าใจ v831 ในส่วนอื่นก่อน (https://wiki.sipeed.com/news/MaixPy3/v831_usage/v831_usage.html)  

### 20240710
หาทางแก้ปัญหาเรื่องการใช้ online tool ในการ quantization  
โดยที่ปัญหาตอนนี้คือ ใส่ onnx model หรือ ncnn model และทำ xxx.zip ตามที่ tool ต้องการแล้ว แต่ทำไม tool ถึงแจ้งว่าหา onnx model หรือ ncnn model ไม่เจอ

![Screenshot 2567-07-10 at 10 11 06](https://github.com/chet-tudtong/V831_pose/assets/166409813/e2b94e0c-0cef-4ffa-b5c4-a1c2b2714fd9)

### 20240711
ลาไปทำธุระด่วน  

### 20240712
ลาไปทำธุระด่วน  

## Week3
### 20240715
สามารถใช้ online tool ในการ quantization ได้แล้ว
ที่ผ่านมาปัญหาเกิดจาก การใช้ macOS ในการ zip file แล้วส่งให้กับ online tool ซึ่งใน zip file ของ macOS นั้น จะมี file/folder บางอย่างเพิ่มเข้ามาด้วย อาจทำให้ online tool ทำงานผิดพลาดได้ ดังนั้น ผมจึงลองทำการ zip file บน windows แล้วส่งให้กับ online tool ปรากฎว่า online tool ทำงานได้  
หรือ zip ด้วย macOS แต่ลบ file ที่เกินมาใน zip ด้วยคำสั่ง  
    zip filename.zip -d "__MACOSX*"  
ก็จะสามารถใช้ได้เช่นกัน  

### 20240716
pose estimation model สำหรับ v831 ไม่มีตัวอย่าง  
ทดลอง pose estimation model สำหรับ platform อื่น (MaixCAM)  https://maixhub.com/model/zoo/401  
ผลคือ ในตัวอย่างของ MaixCAM ใช้ MaixPy library ซึ่งมี YOLOv8 ที่ใช้ในทำ pose estimation มาให้ แต่ใน v831 ซึ่งใช้ MaixPy3 library ไม่มี YOLOv8 มาให้จึงใช้ code ตัวอย่างของ MaixCAM กับ v831 ไม่ได้ ต้องลองหา model ตัวอื่น  

### 20240717  
ลอง YOLOv5 จาก https://github.com/TexasInstruments/edgeai-yolov5/tree/yolo-pose?tab=readme-ov-file  
แต่ยังไม่สำเร็จ

### 20240718
ลาไปทำธุระ

### 20240719
ลาไปทำธุระ

## Week4
### 20240723
ลาไปทำธุระ

### 20240724
ลาไปทำธุระ

### 20240725
ลาไปทำธุระ

### 20240726
ลาไปทำธุระ

## Week5
### 20240730
ลาไปทำธุระ

### 20240731
ลาไปทำธุระ

### 20240801
ลาไปทำธุระ

### 20240802
ลอง YOLOv5 จาก https://github.com/TexasInstruments/edgeai-yolov5/tree/yolo-pose?tab=readme-ov-file  ต่อ

## Week6
### 20240805
ลอง YOLOv5 จาก https://github.com/TexasInstruments/edgeai-yolov5/tree/yolo-pose?tab=readme-ov-file  ต่อ  
  
ปัญหาที่พบ  
- ไม่สามารถสร้าง environment ด้วย pip install -r requirement.txt ได้ เนื่องจาก Mac m1 ที่ใช้ไม่รองรับกับ library บางตัว (onnxruntime==1.10.0) ต้องลงบน Mac ที่เป็น intel cpu
- แม้ว่าใช้ pip install -r requirements.txt แต่บาง library ก็ใช้ไม่ได้ เนื่องจากใหม่เกินไป เช่น numpy ต้อง downgrade ลงมา pip install "numpy<2"

### 20240806
ลอง YOLOv5 จาก https://github.com/TexasInstruments/edgeai-yolov5/tree/yolo-pose?tab=readme-ov-file  ต่อ  
จากปัญหาเมื่อวานที่ไม่สามารถใช้ Mac m1 ได้เพราะว่าไม่รองรับ onnxrumtime==1.10.0 เราสามารถแก้ ให้เป็น onnxruntime>=1.10.0 แล้วจะสามารถสร้าง environment บน Mac m1 ได้
เมื่อสร้าง environment ได้แล้ว สามารถโหลด yolov5s6_pose_640_ti_lite_54p9_82p2.onnx มาใช้ได้ตามตัวอย่าง  
ต่อไปจะทดลอง convert ด้วย online tool ของ v831 ดูว่าจะทำได้หรือไม่

ปัญหาที่พบ
- ตอนนี้เข้าใจว่า ตัว online tools ของ v831 นั้นรับ model ที่มี input size ไม่เกิน 500x500 แต่ model ตัวอย่าง YOLOv5 นี้มี input size 640x640 ทำให้ online tools ไม่สามารถใช้ได้ จาก error นี้

![Screenshot 2567-08-06 at 12 22 07](https://github.com/user-attachments/assets/eb4da921-7c54-4b2a-8e7e-66db964cb5ca)

### 20240807
หาวิธีสร้าง pose model ที่มีขนาด 224x224  
กำลังทำความเข้าใจ YOLOv5 ดูว่าจะทำ model ที่มี input ขนาด 224x224 ได้อย่างไร  

### 20240808
หาวิธีสร้าง pose model ที่มีขนาด 224x224 ต่อ  
จากที่เข้าใจ เพื่อให้ได้ YOLOv5 model ที่มี input ขนาด 224x224 จะต้อง สร้าง YOLOv5 แล้ว train ใหม่ โดย set ให้มี input size เท่ากับ 224x224
แต่พบปัญหาว่า ไม่สามารถ run train.py จาก repo ที่ clone มาจาก Texas Instruments ได้ โดยขึ้น error เกี่ยวกัน "Can't get attribute 'SPPF' on <module 'model.common' และไม่รู้จะแก้อย่างไร จึงคิดว่าจะ clone YOLOv5 จาก Ultralytics แล้วหาทางทำให้เป็น pose model ตามตัวอย่างของ Texas Instruments.

### 20240809
วันนี้ลอง YOLOv8 เพราะมี pose model ให้อยู่แล้ว แล้วลองเปลี่ยน input size ตอน convert เป็น onnx ได้  
ปัญหาที่พบ
- version ของ onnx ที่ใช้ convert model นั้น ใหม่กว่าของ v831 online tools ทำให้ไม่สามารถใช้ online tools ได้ วิธีแก้คือ ต้องกำหนด parameter optset เท่ากับ 17 จะใช้ได้

![Screenshot 2567-08-15 at 22 26 04](https://github.com/user-attachments/assets/0056506e-295b-4cf4-980a-ff15769118c1)

- YOLOv8 ใช้ activation เป็น SiLU ซึ่ง v831 online tools ไม่รองรับ คิดว่าจะต้องเปลี่ยน SiLU ให้เป็นอย่างอื่น แล้วค่อยใช้ online tools

![Screenshot 2567-08-15 at 22 21 01](https://github.com/user-attachments/assets/9d3b6088-6ab0-4513-ab57-34726eb378e0)

## Week7
### 20240813
พยายามทำความเข้าใจว่าจะเปลี่ยน SiLU และ Hardswich เป็นอย่างอื่น เช่น ReLU ได้อย่างไร

### 20240814
พยายามทำความเข้าใจ YOLO architecture เพื่อเปลี่ยน activation function

### 20240815
วันนี้ลองเปลี่ยน activation function ของ YOLOv5 จาก nn.SiLU() เป็น nn.LeakyReLU() ทำให้ error เกี่ยวกับ swish หายไป แต่ก็ยังมี error อยู่ดี แต่ไม่รู้ว่าเป็นอะไร  

![Screenshot 2567-08-15 at 22 23 31](https://github.com/user-attachments/assets/471e12e7-2037-4f6a-afad-8d2f92b47373)

ได้ลองถามไปยัง page ของ MaixHub ได้คำตอบว่า "v831 not support YOLOv5"  

แนวทางแก้ปัญหาต่อจากนี้
1. ลองหาดูว่า v831 ไม่ support ส่วนไหนของ YOLOv5 จากที่เข้าใจก็น่าจะรองรับทุก operation ของ YOLO แล้ว
2. หา model อื่นมาลอง convert ดู

### 20240816
พยายามทำความเข้าใจ YOLO แล้วลอง YOLOv3 ก็ยังไม่ได้  
ลองปรับ opset เป็น 12 เพราะเห็นใน code ของ YOLO ของ Texas Instruments ก็ไม่ได้  

## Week8
### 20240819
ลองทำตามตัวอย่างของ v831 ที่ใช้ YOLO จาก https://github.com/dianjixz/v831_yolo/tree/master?tab=readme-ov-file#这是用于训练-v831-检测模型的仓库  
ก็ติดปัญหาซึ่งยังไม่เข้าใจว่าคืออะไร

![Screenshot 2567-08-19 at 23 08 21](https://github.com/user-attachments/assets/ce2614ed-ab57-4c2c-bdc2-34b76c118be3)


### 20240820
ลอง convert MoveNet model จาก https://github.com/fire717/movenet.pytorch/tree/master  

### 20240821
ลอง convert MoveNet model แล้วสามารถทำได้ แต่เอา model ที่ convert แล้วมาใช้บน KidBright ยังไม่ได้ ขึ้น error ดังนี้  

![Screenshot 2567-08-21 at 21 44 09](https://github.com/user-attachments/assets/34e93921-919b-4317-9687-4e201921b117)

### 20240822
ยังหาวิธีแก้ไม่เจอ ยังหาโค้ดในส่วนที่เกิด error ไม่เจอ อาจต้องใช้ความรู้ C Python Extention ในการทำความเข้าใจ ซึ่งตอนนี้ยังไม่รู้เลย

### 20240823
พยายามทำความเข้าใจ การเขียน C extention สำหรับ Python ซึ่งก็ช่วยให้เข้าใจ code ของ maixpy3 อยู่บ้าง แต่ก็ยังหาส่วนที่เป็น error ไม่เจอ

## Week9
### 20240826
พยายามทำความเข้าใจ การเขียน C extention สำหรับ Python ซึ่งก็ช่วยให้เข้าใจ code ของ maixpy3 อยู่บ้าง แต่ก็ยังหาส่วนที่เป็น error ไม่เจอ

### 20240827
ตอนนี้เข้าใจว่า ในส่วนของ maixpy3 ไม่ได้รองรับในส่วนของ pose เนื่องจากไม่มี decoder ที่เป็น pose แต่ถ้าดูใน github จะพบว่า มี branch ที่มี decoder สำหรับ pose อยู่ด้วย แต่ไม่ได้เอามารวมกับ branch หลัก (https://github.com/sipeed/MaixPy3/tree/py_maix_pose) แต่ยังไม่รู้ว่าจะเอามาใช้ได้อย่างไร  

### 20240828
นอกจากในส่วนของ maixpy3 แล้ว ยังมีส่วนของที่เป็น libmaix ที่เป็นภาษา c ที่อาจนำมาใช้ได้ (https://github.com/sipeed/libmaix/tree/release) ซึ่งมีโค้ดในส่วนที่เป็น decoder แบบ pose แต่ยังไม่รู้ว่าจะเอามาใช้ได้หรือไม่อย่างไร  
ลองทำตามตัวอย่าง แต่ compile ไม่ได้ ไม่เข้าใจว่าเพราะอะไร อาจลองหา Ubuntu 20.04 แบบที่เค้าแนะนำ

### 20240829
ลองลง linux Ubuntu ลงเครื่อง Mac เก่า แล้ว compile ได้ และเอามาใช้บน v831 ได้ (แค่ run ได้ แต่ยังไม่สามารถใช้งานได้ อาจต้องแก้โค้ดก่อน)  
การลง Ubuntu ลงเครื่อง Mac ใช้งานยากและไม่เสถียร คิดว่าต้องหาวิธีอื่น เช่น Docker

### 20240830
ศึกษา Docker เพื่อใช้ compile ตัว libmaix เพื่อใช้กับ v831

## Week10
### 20240902  
สร้าง container สำหรับ compile ตัว libmaix ได้  
  
ปัญหาที่เจอคือ  
code เป็น X86_64 แต่ container เป็น arm64 ทำให้ไม่สามารถ run code ได้  
  
แก้โดย
ใส่ --platform linux/amd64 ตอนสร้าง container

### 20240903  
จากเมื่อสัปดาห์ที่แล้ว เห็นว่ามี code ในส่วนของ pose decoder ใน library (libmaix) และมี source code ตัวอย่างให้ แต่เมื่อ compile มาแล้ว ใช้ไม่ได้ ฟ้อง error ว่า "open center weight file fail" เมื่อไปดูใน source code พบว่ามีการ load "center_weight.bin" ซึ่งไม่รู้ว่าคืออะไร หาบนตัวบอร์ดเองก็ไม่เจอ

### 20240904
### 20240905 
### 20240906
สรุปปัญหาตอนนี้
การพัฒนา software บน V831 แบ่งเป็น 2 ส่วนหลัก ๆ คือ MaixPy3 ซึ่งเป็น Python ซึ่งใช้เป็นตัวที่เรียกใช้ library ที่เป็นภาษาซี (libmaix) อีกที เพื่อประสิทธิภาพในการคำนวน และสามารถใช้ NPU ได้  

จากที่ดู code ใน libmaix นั้น มีการ implement ในส่วนของ pose detection และมีตัวอย่างการใช้งานเป็นภาษาซีให้ แต่พอ compile code ตัวอย่างของ pose detection ซึ่งก็ compile ผ่านและได้ excution file มา แต่พอเอามา run บน v831 ปรากฎว่าตัว excution file ต้องการ "model_int8.bin", "model_int8.param" และ "center_weight.bin" ซึ่งตัว "model_int8.bin" และ "model_int8.param" น่าจะได้จาก convert model คล้าย ๆ กับตัวอย่างอื่น แต่ไม่รู้ว่า "center_weiht.bin" คืออะไร และจะได้มาได้อย่างไร.  

source code ในส่วนของ libmaix นั้นไม่เปิดเผย ทำให้ยากที่จะทำความเข้าใจเวลาที่มีปัญหา และทั้งสอง project (MaixPy3 และ libmaix) ใน GitHub ก็ไม่ได้มีการพัฒนาต่อแล้ว จึงไม่สามารถถามที่ตัว project ได้

แนวทางแก้ปัญหา
ถามทาง maixhub เกี่ยวกับปัญหาที่เจอ และพยายามทำความเข้าใจ code และ ทำความเช้าใจการ implement pose detection มากขึ้น อาจเข้าใจว่า "center_weight.bin" คืออะไร และได้มาอย่างไร

## Week11
### 20240909
### 20240910
### 20240911
### 20240912
### 20240913
จากที่ลองถามทาง MaixHub ก็ไม่ได้คำตอบ  
  
หลังจากที่ศึกษา code ของ libmaix ในสัปดาห์ที่ผ่านมา  
ตอนนี้เข้าใจว่า เราต้องสร้าง และ train model สำหรับ pose detection แล้ว convert ให้เป็นรูปแบบ awnn ด้วย online tool  
ความยากอยู่ที่ online tool อาจไม่สามารถ convert ได้ทุก operation ใน model ของเรา โดยเราอาจต้องแบ่งส่วนที่สามารถ convert ได้ และส่วนที่ convert ไม่ได้ แยกออกจากกัน แล้วส่วนที่ convert ได้ (ซึ่งน่าจะเป็น backbone ของโมเดล) ก็ convert ไป ส่วนที่ convert ไม่ได้ (น่าจะเป็น head) ก็ไม่ต้อง convert แล้วค่อยเอามาต่อกัน

## Week12
### 20240916
### 20240917
พยายามนำ MoveNet model มา convert ให้เป็น awnn format ด้วย online tool ก็สามารถ convert ได้สำเร็จ แต่ยังไม่สามารถ run บน v831 ได้ ซึ่ง error ที่ได้เป็นดังนี้

![Screenshot 2567-09-17 at 22 43 01](https://github.com/user-attachments/assets/84a157cf-546d-44d7-bb3b-61a13a489060)

เข้าใจว่า ในส่วนที่ error นั้น เป็นส่วนของ library ไม่มี source code มาให้ ทำให้ยังไม่เข้าใจว่าทำไมถึง run forward ไม่ได้
