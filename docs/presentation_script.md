# Interaction-adaptive 3D mapping for grasping

## 0:00–0:45 · Motivation and question

Hi, I'm Seungjoon Cha. Think of a robot picking a utensil out of a crowded holder. The gripper has to reach the handle without hitting the rim or another utensil. It needs a detailed map of the places where the fingers might touch and the gaps they have to pass through. If the target moves or the robot chooses a different grasp, those places change.

My question is whether we can update a 3D map in real time and keep more detail near the predicted contacts without increasing the total number of points.

## 0:45–1:50 · The offline prototype

For the prototype, I used wrist stereo from recorded grasp attempts. The robot's joint positions let me align those depth measurements in a common frame. At the recorded grasp pose, I placed a box between the open gripper pads and added a two-centimeter margin around it. Using the recorded pose let me test where to put the extra points before trying to predict contacts online.

Both maps use the same depth measurements. I divide the point cloud into small cubes called voxels and store one averaged point per occupied cube. The baseline uses five-millimeter voxels everywhere. The adaptive map uses smaller voxels inside the box, so fewer measurements get averaged together there. I tune the voxel size outside the box until the map has about as many points as the baseline.

## 1:50–2:52 · DROID

*Point to the box in the two wrist views.*

The blue box marks the same region in both images. The uniform map on the left has 385 points inside it. With two-millimeter voxels inside the box, the adaptive map on the right has 1,789. That's 4.6 times as many points in the box, and both maps store about 44,000 points overall.

Across the DROID test set, grasp-region coverage improved in 37 of 39 episodes. I measured coverage by projecting each map into wrist views held out from the reconstruction and checking what fraction of pixels in the grasp region it covered. When I shifted the box sideways and kept the same point budget, coverage stayed close to the uniform baseline.

## 2:52–3:25 · MuJoCo

MuJoCo gives me the true object surfaces. Near the pads, I counted a visible surface sample as covered if a map point was within two millimeters. By that measure, the adaptive map covered more of the surface in all 400 scenes.

I ran the same grasp planner with each map and executed its choices in simulation. Grasp success was similar for the two maps.

## 3:25–4:00 · Proposed real-time pipeline

*Point to the pipeline at the bottom of the slide.*

For the real-time version, the robot would update the map and track the target as new wrist views come in. It would generate candidate grasps, refine the map around the expected contacts, and use the updated geometry to check clearance and replan the approach.

Next I'll test scenes with less clearance and compare how often grasps succeed with each map. Thank you.
