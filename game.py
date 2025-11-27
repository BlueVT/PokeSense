import tkinter as tk
from PIL import Image, ImageTk, Image as PILImage
import cv2
import torch
from torchvision import transforms, models
from ultralytics import YOLO
import os
import threading
import numpy as np
import time

# -----------------------------
# CONFIG
# -----------------------------
YOLO_WEIGHTS = '../runs/detect/train2/weights/best.pt'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL_DIR = 'classifier/classifier/models'
IMAGE_DIR = 'card_images'  # jpg/png card images

YOLO_TO_CATEGORY = {0:'pokemon',1:'trainer',2:'energy',3:'markers',4:'markers'}

GUI_UPDATE_EVERY_N_FRAMES = 5  # only update GUI every N frames to reduce flicker

# -----------------------------
# LOAD YOLO
# -----------------------------
yolo_model = YOLO(YOLO_WEIGHTS)

# -----------------------------
# LOAD ResNet
# -----------------------------
resnet_models = {}
resnet_transforms = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])
for cat_file in os.listdir(MODEL_DIR):
    if not cat_file.endswith('.pth'):
        continue
    cat_name = cat_file.replace('resnet_','').replace('.pth','')
    path = os.path.join(MODEL_DIR, cat_file)
    checkpoint = torch.load(path, map_location=DEVICE)
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = torch.nn.Linear(num_ftrs, len(checkpoint['class_names']))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(DEVICE)
    model.eval()
    resnet_models[cat_name] = {'model': model, 'classes': checkpoint['class_names']}

# -----------------------------
# Helpers
# -----------------------------
def get_card_image_path(subtype):
    for ext in ['.png','.jpg','.jpeg']:
        path = os.path.join(IMAGE_DIR,f"{subtype}{ext}")
        if os.path.exists(path):
            return path
    return None

def compute_iou(a, b):
    # intersection
    left   = max(a[0], b[0])
    top    = max(a[1], b[1])
    right  = min(a[2], b[2])
    bottom = min(a[3], b[3])

    if right <= left or bottom <= top:
        return 0.0

    inter = (right - left) * (bottom - top)

    # areas
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])

    # IoU
    return inter / (area_a + area_b - inter)

# -----------------------------
# Pokémon / Card Slot
# -----------------------------
class Slot:
    def __init__(self, x, y, name=''):
        self.x = x
        self.y = y
        self.name = name
        self.pokemon = None
        self.tk_image = None
        self.energies = []
        self.energy_images = []
        self.markers = []
        self.marker_images = []
        self.damage = 0
        self.buttons = []

        self.bbox = None
        self.missing_frames = 0
        self.max_missing = 5

    def reset(self):
        self.pokemon = None
        self.tk_image = None
        self.energies.clear()
        self.energy_images.clear()
        self.markers.clear()
        self.marker_images.clear()
        self.damage = 0
        self.bbox = None
        self.missing_frames = 0
        for b in self.buttons: b.destroy()
        self.buttons = []

    def update(self, pk_name, bbox, img_path):
        self.pokemon = pk_name
        self.bbox = bbox
        if img_path:
            img = PILImage.open(img_path).resize((100,140))
            self.tk_image = ImageTk.PhotoImage(img)
        self.missing_frames = 0

    def draw(self, canvas, tk_image_refs):
        tag = f"slot_{self.name}"
        canvas.delete(tag)
        if self.pokemon and self.tk_image:
            canvas.create_image(self.x,self.y,anchor='nw',image=self.tk_image,tags=tag)
            tk_image_refs.append(self.tk_image)

        for i,img in enumerate(self.energy_images):
            canvas.create_image(self.x+80+i*25,self.y+10,anchor='nw',image=img,tags=tag)
            tk_image_refs.append(img)

        for i,img in enumerate(self.marker_images):
            canvas.create_image(self.x+i*25,self.y,anchor='nw',image=img,tags=tag)
            tk_image_refs.append(img)

        canvas.create_text(self.x+50,self.y+150,text=str(self.damage),font=('Arial',16,'bold'),fill='red',tags=tag)

        for b in self.buttons: b.destroy()
        self.buttons=[]
        btn_inc = tk.Button(canvas,text='+',command=lambda:self.change_damage(1,canvas,tk_image_refs))
        btn_dec = tk.Button(canvas,text='-',command=lambda:self.change_damage(-1,canvas,tk_image_refs))
        btn_inc.place(x=self.x+100,y=self.y+120)
        btn_dec.place(x=self.x+130,y=self.y+120)
        self.buttons.extend([btn_inc,btn_dec])

    def change_damage(self,delta,canvas,tk_image_refs):
        self.damage = max(0,self.damage+delta)
        self.draw(canvas,tk_image_refs)

# -----------------------------
# GUI
# -----------------------------
class PokemonGUI:
    def __init__(self,root):
        self.root=root
        self.root.title("Pokemon TCG GUI")

        self.canvas_camera=tk.Canvas(root,width=640,height=480)
        self.canvas_camera.pack(side='left')
        self.canvas_playmat=tk.Canvas(root,width=800,height=480,bg='green')
        self.canvas_playmat.pack(side='right')

        # Bench positions
        self.bench_positions=[(50+150*i,200) for i in range(5)]
        self.active_pos=(self.bench_positions[2][0],self.bench_positions[2][1]-180)

        self.active_slot=Slot(*self.active_pos,name='Active')
        self.bench_slots=[Slot(x,y,f'Bench {i+1}') for i,(x,y) in enumerate(self.bench_positions)]

        self.draw_slots()
        self.tk_image_refs=[]
        self.cap=cv2.VideoCapture(0)
        self.running=True

        self.frame_count=0
        self.last_time=time.time()
        self.fps=0

        threading.Thread(target=self.update_frame,daemon=True).start()

    def draw_slots(self):
        x,y=self.active_pos
        self.canvas_playmat.create_rectangle(x,y,x+100,y+140,outline='yellow',width=3)
        self.canvas_playmat.create_text(x+50,y-10,text='Active',fill='yellow',font=('Arial',12,'bold'))
        for i,slot in enumerate(self.bench_slots):
            x,y=slot.x,slot.y
            self.canvas_playmat.create_rectangle(x,y,x+100,y+140,outline='blue',width=3)
            self.canvas_playmat.create_text(x+50,y-10,text=f'Bench {i+1}',fill='blue',font=('Arial',12,'bold'))

    def update_frame(self):
        while self.running:
            ret, frame=self.cap.read()
            if not ret: continue

            results=yolo_model(frame)
            detected={'pokemon':[], 'energy':[], 'markers':[]}

            for result in results:
                boxes = result.boxes.xyxy.cpu().numpy()
                scores = result.boxes.conf.cpu().numpy()
                labels = result.boxes.cls.cpu().numpy()
                for bbox,score,yolo_cls in zip(boxes,scores,labels):
                    if score<0.5: continue
                    yolo_cls=int(yolo_cls)
                    if yolo_cls not in YOLO_TO_CATEGORY: continue
                    coarse=YOLO_TO_CATEGORY[yolo_cls]
                    x1,y1,x2,y2=map(int,bbox)
                    x_center=(x1+x2)//2
                    y_center=(y1+y2)//2

                    crop=frame[y1:y2,x1:x2]
                    if crop.size==0: continue
                    img_pil=PILImage.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))
                    input_tensor=resnet_transforms(img_pil).unsqueeze(0)
                    if coarse not in resnet_models: continue
                    model=resnet_models[coarse]['model']
                    class_names=resnet_models[coarse]['classes']
                    with torch.no_grad():
                        outputs=model(input_tensor.to(DEVICE))
                        pred_idx=torch.argmax(outputs,dim=1).item()
                        class_name=class_names[pred_idx]

                    cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
                    cv2.putText(frame,f"{coarse}:{class_name}",(x1,y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)

                    if coarse in detected:
                        detected[coarse].append({'name':class_name,'bbox':(x1,y1,x2,y2),'center':(x_center,y_center)})

            # -----------------------------
            # Only update GUI every N frames
            self.frame_count += 1
            if self.frame_count % GUI_UPDATE_EVERY_N_FRAMES != 0:
                continue

            all_slots = [self.active_slot] + self.bench_slots
            updated_slots = set()

            # Persistent Pokémon assignment
            pokemons = detected['pokemon'][:6]
            for pk in pokemons:
                matched_slot=None
                for slot in all_slots:
                    if slot.pokemon:
                        if compute_iou(pk['bbox'], slot.bbox)>0.3:
                            matched_slot=slot
                            break
                img_path=get_card_image_path(pk['name'])
                if matched_slot:
                    matched_slot.update(pk['name'], pk['bbox'], img_path)
                    updated_slots.add(matched_slot)
                else:
                    empty_slot=next((s for s in all_slots if s.pokemon is None), None)
                    if empty_slot:
                        empty_slot.update(pk['name'], pk['bbox'], img_path)
                        updated_slots.add(empty_slot)

            # Increment missing frames
            for slot in all_slots:
                if slot.pokemon and slot not in updated_slots:
                    slot.missing_frames += 1
                    if slot.missing_frames > slot.max_missing:
                        slot.reset()

            # Attach energies/markers based on overlap
            def attach_cards(card_type):
                for card in detected[card_type]:
                    cx,cy = card['center']
                    best_slot=None
                    best_overlap=0
                    for slot in all_slots:
                        if not slot.pokemon: continue
                        x1,y1,x2,y2 = slot.bbox
                        ix = max(0, min(x2,cx+10)-max(x1,cx-10))
                        iy = max(0, min(y2,cy+10)-max(y1,cy-10))
                        overlap = ix*iy
                        if overlap>best_overlap:
                            best_overlap=overlap
                            best_slot=slot
                    if best_slot:
                        img_path=get_card_image_path(card['name'])
                        if not img_path: continue
                        img=PILImage.open(img_path).resize((25,25))
                        tk_img=ImageTk.PhotoImage(img)
                        if card_type=='energy':
                            if card['name'] not in best_slot.energies:
                                best_slot.energies.append(card['name'])
                                best_slot.energy_images.append(tk_img)
                        elif card_type=='markers':
                            if card['name'] not in best_slot.markers:
                                best_slot.markers.append(card['name'])
                                best_slot.marker_images.append(tk_img)

            attach_cards('energy')
            attach_cards('markers')

            # Draw playmat
            self.tk_image_refs.clear()
            for slot in all_slots:
                slot.draw(self.canvas_playmat,self.tk_image_refs)

            # Draw camera feed with FPS
            curr_time = time.time()
            self.fps = 1/(curr_time - self.last_time)
            self.last_time = curr_time

            cv2.putText(frame,f"FPS: {self.fps:.1f}",(10,30),
                        cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)

            cv2_image=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            img=PILImage.fromarray(cv2_image)
            imgtk=ImageTk.PhotoImage(img)
            self.canvas_camera.create_image(0,0,anchor='nw',image=imgtk)
            self.tk_image_refs.append(imgtk)

# -----------------------------
# MAIN
# -----------------------------
if __name__=="__main__":
    root=tk.Tk()
    gui=PokemonGUI(root)
    root.mainloop()
