import mujoco
import numpy as np

# Load the robot
model = mujoco.MjModel.from_xml_path("kuka_iiwa_14/scene.xml")
data = mujoco.MjData(model)

# Work out where every part is, without moving time forward
mujoco.mj_forward(model, data)

for i in range(model.njnt):
    name = model.joint(i).name
    position = data.xanchor[i]   # where the joint is, in meters
    axis = data.xaxis[i]         # the direction it turns around

    print(f"{name}: position {np.round(position, 3)}   axis {np.round(axis, 2)}")

    if i > 0:
        gap = np.linalg.norm(data.xanchor[i] - data.xanchor[i - 1])
        print(f"    distance from previous joint: {gap:.3f} m")