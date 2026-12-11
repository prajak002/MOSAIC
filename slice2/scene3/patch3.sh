#!/bin/bash
# Make scene-3 copies of the slice-2 pipeline (run inside /workspace/scene3).
cp ../slice2/{model2,eval2,atlas2,report2,sim2,amort2}.py .
sed -i 's/from gs2 import/from gs3 import/' model2.py eval2.py atlas2.py
sed -i 's/def __init__(s, kind, H=128, K=4)/def __init__(s, kind, H=128, K=6)/' model2.py
sed -i 's/np.log(0.17), np.log(0.32), np.log(0.014)\], np.float32)/np.log(0.32), np.log(0.32), np.log(0.014)], np.float32)/; s/PHY_STD = np.array(\[0.45, 0.66, 0.72, 0.66, 1.13\]/PHY_STD = np.array([0.45, 0.66, 0.66, 0.66, 1.13]/' model2.py
sed -i 's/np.array(\[0.45, 0.66, 0.72, 0.66, 1.13\])/np.array([0.45, 0.66, 0.66, 0.66, 1.13])/' eval2.py
sed -i 's/BID < 2/BID < 3/g; s/BID == 2/BID >= 3/g' eval2.py
sed -i 's/from scene2 import/from scene3 import/; s/from gen2 import/from gen3 import/' sim2.py
sed -i 's/p.update(mu=ph\[0\], mA1=ph\[1\], mA2=ph\[2\], mB=ph\[3\], dh=ph\[4\]/p.update(mu=ph[0], mA=ph[1], mB=ph[2], mC=ph[3], dh=ph[4]/' sim2.py
sed -i 's/("mA1", D\["new_mA1"\]\[i\])/("mA", D["new_mA"][i])/; s/o\["pose_c_mA1"\]/o["pose_c_mA"]/' sim2.py
sed -i 's/"mA1"/"mA"/g; s/new_mA1/new_mA/g; s/pose_c_mA1/pose_c_mA/g; s/physics_intervention_mA1_mm/physics_intervention_mA_mm/g' atlas2.py
sed -i 's/physics_intervention_mA1_mm/physics_intervention_mA_mm/g' report2.py
grep -c gs3 model2.py eval2.py atlas2.py; grep -n "K=6\|PHY_MEAN =\|PHY_STD =" model2.py; grep -n "mA=ph\|new_mA\|pose_c_mA" sim2.py; grep -c '"mA"' atlas2.py
