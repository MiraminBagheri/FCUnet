import os
os.environ["TF_CPP_MIN_LOG_LEVEL"]="2"; os.environ["CUDA_VISIBLE_DEVICES"]="-1"
import numpy as np, pandas as pd, tensorflow as tf, cv2
from infer_a9_val100 import make_fc2, dice_coefficient, IMG_DIR, MASK_DIR, XLSX, SIZE, BATCH
A9=r"c:\Users\miram\Desktop\Python\Paper\Thesis\Runs\A9_My_Unet_Model_middle_conv_FC2_PReLU_Adam_bce_dice_loss_b4_w4_1730_256_augT"
df=pd.read_excel(XLSX); fn="File Names"; lc="Class Label"
mask_files=df[fn].astype(str).tolist()
labels=(df[lc].astype(str).str.strip().str.lower()=="yes").astype("float32").values
img_files=sorted(os.listdir(IMG_DIR))
def load(path,interp):
    a=cv2.imread(path,cv2.IMREAD_GRAYSCALE)
    a=cv2.resize(a,(SIZE,SIZE),interpolation=interp)
    return a.astype("float32")/255.0
model=make_fc2(); model.load_weights(os.path.join(A9,"The_Weights.h5"))
methods={"INTER_AREA":cv2.INTER_AREA,"INTER_LINEAR":cv2.INTER_LINEAR,"INTER_CUBIC":cv2.INTER_CUBIC,"INTER_LANCZOS4":cv2.INTER_LANCZOS4}
print(f"\n{'cv2 method':16s} {'wDice':>8s} {'labelAcc':>9s}")
for name,m in methods.items():
    X=np.stack([load(os.path.join(IMG_DIR,f),m) for f in img_files])[...,None]
    Y=np.stack([load(os.path.join(MASK_DIR,f),m) for f in mask_files])[...,None]
    pr=model.predict(X,batch_size=BATCH,verbose=0); mp,lp=pr[0],pr[1].ravel()
    nb=len(X)//BATCH
    wd=float(np.mean([float(dice_coefficient(tf.convert_to_tensor(Y[b*BATCH:(b+1)*BATCH]),tf.convert_to_tensor(mp[b*BATCH:(b+1)*BATCH]))) for b in range(nb)]))
    lab=float(((lp>0.5).astype("float32")==labels).mean())
    print(f"{name:16s} {wd:8.4f} {lab:9.4f}")
print("\n(target: training.csv A9 ep172 val_mask_dice=0.879, label_acc=0.69)")
