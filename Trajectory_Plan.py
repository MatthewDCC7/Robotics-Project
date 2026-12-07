import time
import mujoco
import mujoco.viewer
import numpy as np

model = mujoco.MjModel.from_xml_path("kuka_iiwa_14/scene.xml")
# loads the robot and scene model from the xml
data = mujoco.MjData(model)
# creates a variable that saves robot data

d1 = 0.1575
d2 = 0.2025
d3 = 0.2045
d4 = 0.2155
d5 = 0.1845
d6 = 0.2155
d7 = 0.081
# the above are the distances in meters from each joint to the next

Damp = 0.05
goal = np.array([0.6, 0.5, 0.1575]) # goal xyz coordinates
start = np.array([0.0, 0.6, 0.0, -1.2, 0.0, 0.8, 0.0]) # 7 joint angle start positions

data.qpos[:7] = start # sets all 7 joints to meet the start position criteria
data.ctrl[:] = start  # the motors are set to a starting position target


def TMatrix(q):
     theta1, theta2, theta3, theta4, theta5, theta6, theta7 = q
#     RX = np.array([1,       0,             0],
#              [0, np.cos(theta1), -np.sin(theta1)],
#              [0, np.sin(theta1), np.cos(theta1)])

#     RY = np.array([np.cos(theta1),  0, np.sin(theta1)],
#              [0,               1,      0],
#              [-np.sin(theta1), 0, np.cos(theta1)])

#     RZ = np.array([np.cos(theta1), -np.sin(theta1), 0],
#              [np.sin(theta1), np.cos(theta1),  0],
#              [0,                     0,        1])

     TB0 = np.array([[np.cos(theta1), -np.sin(theta1), 0,     0],
               [np.sin(theta1), np.cos(theta1),  0,     0],
               [0,                     0,        1,    d1],
               [0,                     0,        0,     1]])

     T01 = np.array([[np.cos(theta2),   0, np.sin(theta2),     0],
               [0,                1,       0,            0],
               [-np.sin(theta2),  0, np.cos(theta2),    d2],
               [0,                0,       0,            1]])

     T12 = np.array([[np.cos(theta3), -np.sin(theta3), 0,     0],
               [np.sin(theta3), np.cos(theta3),  0,     0],
               [0,                     0,        1,    d3],
               [0,                     0,        0,     1]])

     T23 = np.array([[np.cos(-theta4),   0, np.sin(-theta4),     0],
               [0,                1,       0,            0],
               [-np.sin(-theta4),  0, np.cos(-theta4),    d4],
               [0,                0,       0,            1]])

     T34 = np.array([[np.cos(theta5), -np.sin(theta5), 0,     0],
               [np.sin(theta5), np.cos(theta5),  0,     0],
               [0,                     0,        1,    d5],
               [0,                     0,        0,     1]])

     T45 = np.array([[np.cos(theta6),   0, np.sin(theta6),     0],
               [0,                1,       0,            0],
               [-np.sin(theta6),  0, np.cos(theta6),    d6],
               [0,                0,       0,            1]])
 
     T5E = np.array([[np.cos(theta7), -np.sin(theta7), 0,     0],
               [np.sin(theta7), np.cos(theta7),  0,     0],
               [0,                     0,        1,    d7],
               [0,                     0,        0,     1]])
     # units in meters, above are the transformation matricies of each joint of the kuka

     return TB0, T01, T12, T23, T34, T45, T5E

def FK(q): # calulates the Forward kinematics
     
     TB0, T01, T12, T23, T34, T45, T5E = TMatrix(q) # calls the transformation matricies for each joint   
     TBE = TB0 @ T01 @ T12 @ T23 @ T34 @ T45 @ T5E # Calculates the transformation matrix of the end efector in the base frame
    
     return TBE[:3,3] # returns the position vector from the base

def Jacob(q): # calculates the jacobian matricies of the kuka
     
     TB0, T01, T12, T23, T34, T45, T5E = TMatrix(q)
     # calls the transformation matricies for each joint   
     
     T_B1 = TB0 
     T_B2 = TB0 @ T01 
     T_B3 = TB0 @ T01 @ T12
     T_B4 = TB0 @ T01 @ T12 @ T23
     T_B5 = TB0 @ T01 @ T12 @ T23 @ T34
     T_B6 = TB0 @ T01 @ T12 @ T23 @ T34 @ T45 
     TBE  = TB0 @ T01 @ T12 @ T23 @ T34 @ T45 @ T5E
     
# links the transformation matricies together from the base to each joint and then the total

     S1 = np.array([[0],
                   [0],
                   [1],
                   [0],
                   [0],
                 [0.158]])

     S2 = np.array([[0],
               [1],
               [0],
               [0],
               [0],
               [0.36]])

     S3 = np.array([[0],
                   [0],
                   [1],
                   [0],
                   [0],
                 [0.564]])

     S4 = np.array([[0],
               [-1],
               [0],
               [0],
               [0],
               [0.78]])

     S5 = np.array([[0],
               [0],
               [1],
               [0],
               [0],
               [0.964]])

     S6 = np.array([[0],
               [1],
               [0],
               [0],
               [0],
               [1.18]])

     S7 = np.array([[0],
               [0],
               [1],
               [0],
               [0],
               [1.261]])

# above are the twists of each joint [w/v] the top three numbers are used for the rotation axis

     w1 = S1[:3, 0]
     w2 = S2[:3, 0]
     w3 = S3[:3, 0]
     w4 = S4[:3, 0]
     w5 = S5[:3, 0]
     w6 = S6[:3, 0]
     w7 = S7[:3, 0]
     
# above takes out the axis of rotation from the home twists 

     A1 = T_B1[:3,:3] @ w1
     A2 = T_B2[:3,:3] @ w2
     A3 = T_B3[:3,:3] @ w3
     A4 = T_B4[:3,:3] @ w4
     A5 = T_B5[:3,:3] @ w5
     A6 = T_B6[:3,:3] @ w6
     A7 = TBE[:3,:3]  @ w7
     
# above calculates the angular part of the jacobian per joint 

     pos1 = T_B1[:3,3]
     pos2 = T_B2[:3,3]
     pos3 = T_B3[:3,3]
     pos4 = T_B4[:3,3]
     pos5 = T_B5[:3,3]
     pos6 = T_B6[:3,3]
     pos7 = TBE[:3,3]
     posE = TBE[:3,3]
# these hold where the joints and effector are
     
     RB0 = TB0[:3,:3]
     R01 = T01[:3,:3]
     R12 = T12[:3,:3]
     R23 = T23[:3,:3]
     R34 = T34[:3,:3]
     R45 = T45[:3,:3]
     R5E = T5E[:3,:3]
# takes the rotation maxtrix from the tranfromation of each joint

     Jv1 = np.cross(A1, posE - pos1)
     Jv2 = np.cross(A2, posE - pos2)
     Jv3 = np.cross(A3, posE - pos3)
     Jv4 = np.cross(A4, posE - pos4)
     Jv5 = np.cross(A5, posE - pos5)
     Jv6 = np.cross(A6, posE - pos6)
     Jv7 = np.cross(A7, posE - pos7)
# calculates the position jacobian with the cross product of the rotational axis and position vector

     JacT = np.array([Jv1, Jv2, Jv3, Jv4, Jv5, Jv6, Jv7]) 
# this calculates the position part of the jacobian and combines them into one matrix
     Jv = JacT.T
     
     Jw = np.array([A1, A2, A3, A4, A5, A6, A7]).T
# takes the angluar jacobians and combines them into one matrix
     
     J = np.vstack([Jw, Jv])
# combines the angular and position jacobian to create the full jacobian
     
     return J 

def IK(q, target):
     
     error = target - FK(q)
# the difference from the end effector current position to the target position

     distance = np.linalg.norm(error)
     # combines the XYZ components into one distance, that distance being how far the end effector is from target
     
     if distance > 0.02:
          error = error *(0.02/ distance)
     # keep all steps small so the end effector doesnt jump
     
     Jv = Jacob(q)[3:, :]
     # takes into accound only the position part of the jacobian
     
     dq = 0.5 * Jv.T @ error 
     # change in joint angles 
     
     return q + dq

np.round(FK(start), 3)
# rounds the decimals to 3 decimal spaces from the forward kinematics, this is for tidyness

p0 = FK(start)
# the starting position based on the joint angles of the kuka

via = (p0 + goal) / 2 + np.array([0, 0, 0.15])
#qt = q0 + s*(goal_q - q0)
# takes the initial position and the goal positions average, raised by 0.15 m to go over the ball.

t1 = 1.5 # seconds to start
t2 = 1.5 # seconds to goal


q = start.copy()
# sets the initial position of the kuka

step = 0


with mujoco.viewer.launch_passive(model, data) as viewer:
     # starts the mujoco view
     while viewer.is_running():
          # keeps the window open
     
          step = step + 1
          if step % 600 == 0:
               q = start.copy()
          # every 600 passes (6s), the arm is reset to starting position
               
               viewer.sync()
               time.sleep(1.0)
          # holds arm at the goal position for one second.
          if step % 600 > 300:
               
               t = (step % 600 - 300) * 0.01 
          # time calculated based on step
          
               if t < t1: # piece 1
                        tau = t / t1
                        s = 3*tau**2 - 2*tau**3
                        target = p0 + s * (via - p0)
               else: # piece 2
                        tau = min((t - t1) / t2, 1.0) # held at 1 after piece 2
                        s = 3*tau**2 - 2*tau**3
                        target = via + s * (goal - via)
               for i in range(10):
                    q = IK(q, target)
          # runs 10 steps so the end effector reaches target  
                        
          data.qpos[:7] = q 
          # each joint is set so that it moves with angle q per joint
                                  
          mujoco.mj_forward(model, data)
        # computes where each part of the kuka is based on joint angles
                   
          viewer.sync()
          # updates the viewer with a new frame based on the motion of the joint angles
          
          time.sleep(0.01)
          # time between each step the arm takes
