import time

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import open3d as o3d
import os
from PIL import Image
import pandas as pd
import pickle
import math
from matplotlib.ticker import MultipleLocator

from viz_helpers import *

from helpers import euler_to_se3
matplotlib.use('TkAgg')
plt.ioff()
def visualize(data):
    # Create the heatmap
    plt.imshow(data, cmap='rainbow') # 'viridis' is a common colormap

    # Add a colorbar for reference
    plt.colorbar(label="Value")

    # Add a title (optional)
    plt.title("Heatmap of NumPy Array")

    # Display the plot
    plt.show()

def visualize_pc(data):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(data)

    # Visualize the point cloud
    o3d.visualization.draw_geometries([pcd], window_name='Open3D Point Cloud')


def plot_xyz_rpy_map_vs_sonar(df_fil_nav, df_fil_sonar):
    # plot Roll Pitch Heading
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1)
    ax1.plot(df_fil_nav['t'].tolist(), df_fil_nav['rol'].tolist(), '-', linewidth=1, label='nav',
             color='black')  # 'o-' for markers and lines
    ax1.plot(df_fil_sonar['t'].tolist(), df_fil_sonar['Roll_deg'].tolist(), '-', linewidth=1, label='sonar',
             color='red')  # 'o-' for markers and lines
    ax1.set_xlabel('time (t)')
    ax1.set_ylabel('Roll')
    # Add a grid for better readability
    ax1.grid(True)
    ax1.legend()

    ax2.plot(df_fil_nav['t'].tolist(), df_fil_nav['pit'].tolist(), '-', linewidth=1,
             color='black', )  # 'o-' for markers and lines
    ax2.plot(df_fil_sonar['t'].tolist(), df_fil_sonar['Pitch_deg'].tolist(), '-', linewidth=1,
             color='red')  # 'o-' for markers and lines
    ax2.set_xlabel('time (t)')
    ax2.set_ylabel('Pitch')

    ax3.plot(df_fil_nav['t'].tolist(), df_fil_nav['hdg'].tolist(), '-', linewidth=1,
             color='black')  # 'o-' for markers and lines
    ax3.plot(df_fil_sonar['t'].tolist(), df_fil_sonar['Heading_deg'].tolist(), '-', linewidth=1,
             color='red')  # 'o-' for markers and lines
    ax3.set_xlabel('time (t)')
    ax3.set_ylabel('Heading')
    plt.show()

    # plot Northing, Easting and Depth -- (x,y, z)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1)
    ax1.plot(df_fil_nav['t'].tolist(), df_fil_nav['utm_e'].tolist(), '-', linewidth=1, label='nav',
             color='black')  # 'o-' for markers and lines
    ax1.plot(df_fil_sonar['t'].tolist(), df_fil_sonar['Easting'].tolist(), '-', linewidth=1, label='sonar',
             color='red')  # 'o-' for markers and lines
    ax1.set_xlabel('time (t)')
    ax1.set_ylabel('Easting (meters)')
    # Add a grid for better readability
    ax1.grid(True)
    ax1.legend()

    ax2.plot(df_fil_nav['t'].tolist(), df_fil_nav['utm_n'].tolist(), '-', linewidth=1,
             color='black', )  # 'o-' for markers and lines
    ax2.plot(df_fil_sonar['t'].tolist(), df_fil_sonar['Northing'].tolist(), '-', linewidth=1,
             color='red')  # 'o-' for markers and lines
    ax2.set_xlabel('time (t)')
    ax2.set_ylabel('Northing (meters)')

    ax3.plot(df_fil_nav['t'].tolist(), df_fil_nav['dep'].tolist(), '-', linewidth=1,
             color='black')  # 'o-' for markers and lines
    ax3.plot(df_fil_sonar['t'].tolist(), df_fil_sonar['Depth'].tolist(), '-', linewidth=1,
             color='red')  # 'o-' for markers and lines
    ax3.set_xlabel('time (t)')
    ax3.set_ylabel('Depth (meters)')
    plt.show()


def plot_map_nav_overlayed(X_grid, Y_grid, map, df_fil_nav, df_fil_sonar, poses_sonar):
    # Create a figure and an axes object
    fig, ax = plt.subplots(figsize=(7, 6))


    #Heatmap of elevation
    hm = ax.pcolormesh(X_grid, Y_grid, map, shading="nearest", cmap="viridis")
    fig.colorbar(hm, ax=ax, label="Elevation")



    #Overlay trajectory
    #Plot the UTM coordinates
    ax.plot(df_fil_nav['utm_e'].tolist(), df_fil_nav['utm_n'].tolist(), '--', linewidth=2, label='Trajectory',
            color='black', alpha=0.5)  # 'o-' for markers and lines
    ax.plot(df_fil_sonar['Easting'].tolist(), df_fil_sonar['Northing'].tolist(), '-', linewidth=1,
            label='Trajectory_sonar', color='red')  # 'o-' for markers and lines

    ''' For 3D '''
    fig, ax = plt.subplots(1, 1, figsize=(7, 6), subplot_kw={'projection': '3d'})
    ax.plot_surface(X_grid, Y_grid, map, color='white', edgecolor='grey', alpha=0.2)  # 'viridis' is an example colormap
    ax.plot(df_fil_nav['utm_e'].tolist(), df_fil_nav['utm_n'].tolist(),df_fil_nav['dep'].tolist(), '--', linewidth=2, label='Trajectory',
            color='black', alpha=0.5)  # 'o-' for markers and lines
    ax.plot(df_fil_sonar['Easting'].tolist(), df_fil_sonar['Northing'].tolist(), (df_fil_sonar['Depth']).tolist(), '-', linewidth=1,
            label='Trajectory_sonar', color='red')  # 'o-' for markers and lines
    for pose in poses_sonar:
        #plot_pose3_on_axes(ax, pose, axis_length=1.0)
        origin = pose[:3, 3] - [0, 0, 4.0]
        R = pose[:3, :3]

        # Extract local axes
        x_axis = R[:, 0]
        y_axis = R[:, 1]
        z_axis = R[:, 2]

        # Draw arrows
        ax.quiver(*origin, *x_axis, length=1.0, color='r')
        ax.quiver(*origin, *y_axis, length=1.0, color='g')
        ax.quiver(*origin, *z_axis, length=1.0, color='b')

    # Add labels and title
    ax.set_xlabel('Easting (meters)')
    ax.set_ylabel('Northing (meters)')
    ax.set_title('UTM Coordinate Plot')
    ax.set_aspect("equal",  adjustable='box')  # optional—nice for maps
    ax.zaxis.set_major_locator(MultipleLocator(2))

    # Add a grid for better readability
    ax.grid(True)
    ax.legend()
    plt.show()


def vis_cooked_data(pickle_loc, PC_loc, map_file, x_min, y_min, res):


    map = np.load(map_file, allow_pickle=True)

    #calculate coordinates
    rows, cols = np.arange(map.shape[0]), np.arange(map.shape[1])
    cols = x_min + cols * res
    rows = y_min + rows * res

    # prepare for plotting
    X_grid, Y_grid = np.meshgrid(cols, rows)
    # map = map.T # this needs to be transposed because

    if os.path.exists(PC_loc):
        print("loading Point Cloud ", PC_loc)
        PC = np.load(PC_loc)

    matplotlib.use('TkAgg')
    # Enable interactive mode
    plt.ion()
    fig, ax = plt.subplots()
    files = os.listdir(pickle_loc)
    files.sort()
    sensor_poses = []
    sensor_x = []
    sensor_y = []
    for index, pkls in enumerate(files):
        if index % 17 != 0:
            continue
        filename = "{}/{}".format(pickle_loc, pkls)
        with open(filename, 'rb') as f:
            img_base_name = os.path.basename(filename)
            state = pickle.load(f)
            img = state["ImagingSonar"]
            pose = state["PoseSensor"]
            sensor_poses.append(pose)
            origin = pose[:3, 3]
            sensor_x.append(origin[0])
            sensor_y.append(origin[1])
            s = img.shape
            if index == 0:
                im = ax.imshow(img)
            else:
                im.set_data(img)
            ax.set_title(f"Displaying: {img_base_name}")
            fig.canvas.draw()
            fig.canvas.flush_events()
            time.sleep(0.001)
    # Disable interactive mode (optional)
    plt.ioff()

    ''' For 2D heat map'''

    # Create a figure and an axes object
    fig, ax = plt.subplots(figsize=(7, 6))

    # Heatmap of elevation
    hm = ax.pcolormesh(X_grid, Y_grid, map, shading="nearest", cmap="rainbow")
    fig.colorbar(hm, ax=ax, label="Elevation")

    # Overlay trajectory
    # Plot the UTM coordinates
    ax.plot(PC[:, 0], PC[:, 1], '-', linewidth=2, label='PC trajectory',
            color='black', alpha=0.5)  # 'o-' for markers and lines
    #ax.plot(sensor_x, sensor_y, '-', linewidth=1,
    #        label='Trajectory_sonar', color='red')  # 'o-' for markers and lines

    ''' For 3D '''
    fig, ax = plt.subplots(1, 1, figsize=(7, 6), subplot_kw={'projection': '3d'})
    #ax.plot_surface(X_grid, Y_grid, map, color='white', edgecolor='grey', alpha=0.2)  # 'viridis' is an example colormap
    #visualize the point cloud altimeter
    ax.plot(PC[:, 0], PC[:, 1],PC[:, 2], '-', linewidth=3,
            label='Trajectory',
            color='black', alpha=0.5)  # 'o-' for markers and lines
    for pose in sensor_poses:
        # plot_pose3_on_axes(ax, pose, axis_length=1.0)
        origin = pose[:3, 3]
        R = pose[:3, :3]

        # Extract local axes
        x_axis = R[:, 0]
        y_axis = R[:, 1]
        z_axis = R[:, 2]

        # Draw arrows
        ax.quiver(*origin, *x_axis, length=1.0, color='r')
        ax.quiver(*origin, *y_axis, length=1.0, color='g')
        ax.quiver(*origin, *z_axis, length=1.0, color='b')


    # Add labels and title
    ax.set_xlabel('Northing (meters)')
    ax.set_ylabel('Easting (meters)')
    ax.set_title('UTM Coordinate Plot')
    ax.set_aspect("equal", adjustable='box')  # optional—nice for maps
    ax.zaxis.set_major_locator(MultipleLocator(2))

    # Add a grid for better readability
    ax.grid(True)
    ax.legend()
    plt.show()




'''
Visualize point cloud
'''
# data2 = np.load('./data/scene_aerial_01/PC.npy')
# visualize_pc(data2)
# Convert and visualize the data

# with open("/home/pkaveti/Downloads/sim_data/filtered_lcmlog_MB_FLS_heading.pkl", 'rb') as f:
#     state = pickle.load(f)

# mesh_path = "/home/pkaveti/software/neusis_ngp/experiments/Gemini_132429_PC/meshes"
# meshes = os.listdir(mesh_path)
# meshes.sort()
# for mesh in meshes[-1:]:
#     data = np.load(os.path.join(mesh_path, mesh))
#     visualize(data)
#     time.sleep(1)
# data_gt = np.load("/home/pkaveti/software/ypin_final/neusis_ngp/data/Gemini_lass/heightmap_gt.npy")
# visualize(data_gt)
# data2 = np.load('/home/pkaveti/software/neusis_ngp/data/Gemini_132429/PC.npy')
# visualize_pc(data2)
# data2 = np.load('/home/pkaveti/software/neusis_ngp/data/Gemini_132429/PC_heightmap.npy')
# visualize_pc(data2)
# data_gt = np.load("/home/pkaveti/software/ypin_final/neusis_ngp/tmp_mesh/Gemini_lass/10041351/00051858.npy")
# visualize(data_gt)

def sanity_check_cooked_data(map_file, PC_loc, x_min, y_min, res):
    map = np.load(map_file, allow_pickle=True)
    if os.path.exists(PC_loc):
        print("loading Point Cloud ", PC_loc)
        PC = np.load(PC_loc)

x_min = -50.46272  # min x coordinate of the map (Easting)
y_min = -50.46272  # min y coordinate of the map (Northing)
res = 0.09856  # resolution of the map in meters
# vis_cooked_data("/home/pkaveti/software/neusis_ngp/data/scene_aerial_01/Data", "/home/pkaveti/software/neusis_ngp/data/scene_aerial_01/PC.npy", "/home/pkaveti/software/neusis_ngp/data/scene_aerial_01/heightmap_gt.npy", x_min, y_min, res)
x_min = 584638.59836468  # min x coordinate of the map (Easting)
y_min = 4067223.9011  # min y coordinate of the map (Northing)
res = 1.0  # resolution of the map in meters
#vis_cooked_data("/home/pkaveti/software/neusis_ngp/data/Gemini_132429/Data", "/home/pkaveti/software/neusis_ngp/data/Gemini_132429/PC.npy", "/home/pkaveti/software/neusis_ngp/data/Gemini_132429/heightmap_gt.npy", x_min, y_min, res)

x_max = 584345  # max x coordinate of the map (Easting)
x_min = 584245  # min x coordinate of the map (Easting)
y_max = 4067870  # max y coordinate of the map (Northing)
y_min = 4067770  # min y coordinate of the map (Northing)
z_max = -543  # max z coordinate of the map (Depth), rough estimate is enough, used for centering during training
z_min = -552  # min z coordinate of the map (Depth),  rough estimate is enough, used for centering during training

cube_center = np.array([(x_max + x_min)/2.0, (y_max + y_min)/2.0, (z_max + z_min)/2.0])
map = np.load("/home/pkaveti/software/ypin_final/neusis_ngp/data/Gemini_lass2/heightmap_gt.npy", allow_pickle=True)
visualize(map)
PC_loc = "/home/pkaveti/software/ypin_final/neusis_ngp/data/Gemini_lass2/PC.npy"
if os.path.exists(PC_loc):
    print("loading Point Cloud ", PC_loc)
    PC = np.load(PC_loc)
pc_centered = PC - cube_center

x_max = 40  # max x coordinate of the map (Easting)
x_min = -80  # min x coordinate of the map (Easting)
y_max = 40  # max y coordinate of the map (Northing)
y_min = -80  # min y coordinate of the map (Northing)
z_max = -626  # max z coordinate of the map (Depth), rough estimate is enough, used for centering during training
z_min = -640  # min z coordinate of the map (Depth),  rough estimate is enough, used for centering during training

x_max = 584720  # max x coordinate of the map (Easting)
x_min = 584640  # min x coordinate of the map (Easting)
y_max = 4067260  # max y coordinate of the map (Northing)
y_min = 4067220  # min y coordinate of the map (Northing)
z_max = -633  # max z coordinate of the map (Depth), rough estimate is enough, used for centering during training
z_min = -638  # min

cube_center = np.array([(x_max + x_min)/2.0, (y_max + y_min)/2.0, (z_max + z_min)/2.0])
PC_loc = "/home/pkaveti/software/neusis_ngp/data/Gemini_132429_small/PC.npy"
if os.path.exists(PC_loc):
    print("loading Point Cloud ", PC_loc)
    PC = np.load(PC_loc)
pc_centered = PC - cube_center
print(PC[:, 0].max(), PC[:, 0].min())
print(PC[:, 1].max(), PC[:, 1].min())
print(PC[:, 2].max(), PC[:, 2].min())
print("-------------centered---------")
print(pc_centered[:, 0].max(), pc_centered[:, 0].min())
print(pc_centered[:, 1].max(), pc_centered[:, 1].min())
print(pc_centered[:, 2].max(), pc_centered[:, 2].min())
# Create a figure and an axes object
fig, ax = plt.subplots(figsize=(7, 6))

# Overlay trajectory
# Plot the UTM coordinates
# ax.plot(PC[:, 0], PC[:, 1], '-', linewidth=2, label='PC trajectory',
#         color='black', alpha=0.5)  # 'o-' for markers and lines
ax.plot(pc_centered[:, 0], pc_centered[:, 1], '-', linewidth=2, label='PC trajectory',
        color='red', alpha=0.5)  # 'o-' for markers and lines


x_max = 50.46272  # max x coordinate of the map (Easting)
x_min = -50.46272  # min x coordinate of the map (Easting)
y_max = 50.46272  # max y coordinate of the map (Northing)
y_min = -50.46272  # min y coordinate of the map (Northing)
z_max = -4.03  # max z coordinate of the map (Depth), rough estimate is enough, used for centering during training
z_min = -9.03  # min z coordinate of the map (Depth),  rough estimate is enough, used for centering during training
cube_center = np.array([(x_max + x_min)/2.0, (y_max + y_min)/2.0, (z_max + z_min)/2.0])
PC_loc = "/home/pkaveti/software/neusis_ngp/data/scene_aerial_01/PC.npy"
if os.path.exists(PC_loc):
    print("loading Point Cloud ", PC_loc)
    PC = np.load(PC_loc)
pc_centered = PC - cube_center

fig, ax = plt.subplots(1, 1, figsize=(7, 6), subplot_kw={'projection': '3d'})
# ax.plot_surface(X_grid, Y_grid, map, color='white', edgecolor='grey', alpha=0.2)  # 'viridis' is an example colormap
# visualize the point cloud altimeter
ax.plot(pc_centered[:, 0], pc_centered[:, 1], pc_centered[:, 2], '-', linewidth=3,
        label='Trajectory',
        color='black', alpha=0.5)  # 'o-' for markers and lines

plt.show()

data_root = "/home/pkaveti/data/20221114v1_SR2" #"/home/pkaveti/Downloads/20231010v2_SR1" #"/home/pkaveti/data/20221114v1"
image_folder = "scene_132429"
lass_folder = "SpongeRidge_MAUV_Topo1m_UTM_ROI" #"SpongeRidge_LASS_Topo_5cm_UTM_ROI" # "SpongeRidge_MAUV_Topo1m_UTM_ROI"
nav_data = os.path.join(data_root, "maps/nav_raw_20221114/nav_raw.npy") #"/home/pkaveti/Downloads/20231010v2_SR1/maps/nav_navadj_20231010_survey_fls/nav_adj.npy" # "/home/pkaveti/data/20221114v1/maps/nav_raw_20221114/nav_raw.npy"
img_nav_data = os.path.join(data_root, "scene_132429/ImageData.csv") #"/home/pkaveti/Downloads/sim_data/pose_labels.csv" # "/home/pkaveti/Downloads/20231010v2_SR1/1339L-1417L_images/img_navdata.csv" #"/home/pkaveti/data/20221114v1/scene_132429/ImageData.csv"

#conf for each dataset

'''
Geoformat
(0) x-coord upper-left corner.
(1) w-e pixel resolution.
(2) row rotation (0).
(3) y-coord upper-left.
(4) column rotation (0).
(5) n-s pixel resolution (negative for a north-up image)
'''

geoformat = np.load(os.path.join(data_root, "maps",lass_folder,"geoformat.npy"), allow_pickle=True)
print(geoformat)
map_res_e = geoformat[1] #y
map_res_n = geoformat[5] #x
origin_e = geoformat[0] # in utm y
origin_n = geoformat[3] # in utm x

'''Load the map '''
map = -1.0 * np.load(os.path.join(data_root, "maps",lass_folder,"map.npy"), allow_pickle=True)

# X, Y are 2D grids (from np.meshgrid), Z is 2D heights with the same shape
# traj_x, traj_y are 1D arrays for your path
rows, cols = np.arange(map.shape[0]), np.arange(map.shape[1])
cols =  origin_e + cols *  map_res_e
rows = origin_n + rows * map_res_n


# prepare for plotting
X_grid, Y_grid = np.meshgrid(cols, rows)

''' load nav data of the bathymetry '''
data = np.load(nav_data, allow_pickle=True)
nav_data = data.item()
df = pd.DataFrame(nav_data)

# these are the time stamps for sonar sequence - 1339L-1417L_images
# we are extracting the navigation data corresponding to this sonar image sequence
#SR1
# df_nav = df[(df['t'] >= 1696970357.500016)  & (df['t'] <= 1696972637.907678)]
# df_nav = df_nav.reset_index(drop=True)
# #convert radians to degrees
# df_nav['rol_rad'] = df_nav['rol'] * math.pi / 180
# df_nav['pit_rad'] = df_nav['pit'] * math.pi / 180
# df_nav['hdg_rad'] = df_nav['hdg'] * math.pi / 180

#SR2
df_nav = df[(df['t'] >= 1668461069.497452)  & (df['t'] <= 1668461130)]  #1668461675.165712 #1668461134.573512


#get northing and easting limits
min_e, max_e  = df_nav['utm_e'].min(), df_nav['utm_e'].max()
min_n, max_n = df_nav['utm_n'].min(), df_nav['utm_n'].max()
arg_y = np.argwhere(cols < max_e).max()
arg_x = np.argwhere(rows > min_n).max()

# X_grid = X_grid[0: arg_y, 0:arg_x]
# Y_grid = Y_grid[0: arg_y, 0:arg_x]
# map_viz = map[0: arg_y, 0:arg_x]
map_viz = map

''' Load sonar image processed nav data '''
#sr1
# df = pd.read_csv(img_nav_data, skiprows=5)
# df.rename(columns={'# utime': 't'}, inplace=True)
# df['t'] = df['t'] * 1e-6
# df_sonar = df[(df['t'] >= 1696970357.500016)  & (df['t'] <= 1696972637.907678)]
# df_sonar = df_sonar.reset_index(drop=True)
# #convert radians to degrees
# df_sonar['Roll_deg'] = df_sonar['Roll'] * 180 / math.pi
# df_sonar['Pitch_deg'] = df_sonar['Pitch'] * 180 / math.pi
# df_sonar['Heading_deg'] = df_sonar['Heading'] * 180 / math.pi

#sr2
df = pd.read_csv(img_nav_data)
df.rename(columns={'UTIME': 't', '#X' : 'Northing', 'Y': 'Easting', 'Z' : 'Depth', 'R': 'Roll', 'P' : 'Pitch', 'H' : 'Heading'}, inplace=True)
df['Easting'] = origin_e + df['Easting'] + 120
df['Northing'] = origin_n + df['Northing'] - 80
df['Heading'] = (df['Heading'] - math.pi/2)
df['t'] = df['t'] * 1e-6
df_sonar = df[(df['t'] >= 1668461069.497452)  & (df['t'] <= 1668461130)] #1668461675.165712 #1668461134.573512
df_sonar = df_sonar.iloc[::7]
df_sonar = df_sonar.reset_index(drop=True)


#Sim
# df_sonar = pd.read_csv(img_nav_data)
# df_sonar.rename(columns={'UTIME': 't', '#X' : 'Easting', 'Y': 'Northing', 'Z' : 'Depth', 'R': 'Roll', 'P' : 'Pitch', 'H' : 'Heading'}, inplace=True)
# df_sonar['Easting'] = df_sonar['Easting']
# df_sonar['Northing'] = df_sonar['Northing']


# plot_map_nav_overlayed(X, Y, map_viz, df_nav, df_sonar)
#
# plot_xyz_rpy_map_vs_sonar(df_nav, df_sonar)

poses_nav = []
poses_sonar = []
# for index, row in df_nav.iterrows():
#     if index % 5 == 0 and index <= 3000 :
#         pose = euler_to_se3(row.utm_e, row.utm_n, row.dep, row.rol_rad, row.pit_rad, row.hdg_rad)
#         poses_nav.append(pose)

for index, row in df_sonar.iterrows():
    if index % 7  == 0  and index <= 1200: #index % 617  == 0  and index <= 5000 :  #index % 29  == 0  and index <= 3000 for SR1
        pose = euler_to_se3(row.Easting, row.Northing, row.Depth, row.Roll, row.Pitch, row.Heading)
        poses_sonar.append(pose)
plot_map_nav_overlayed(X_grid, Y_grid, map_viz, df_nav, df_sonar, poses_sonar)
# plot_pose3(2,poses_nav,axis_length=0.5)
#plot_pose3(2,poses_sonar, axis_length=1.0)
plt.show()





'''
Prepare dataset for NeRF
'''
save_path = os.path.join(data_root, "nerf_data")
''' Save height map from bathymetric map'''
np.save(os.path.join(save_path, "heightmap_gt.npy"), map)

''' Save point cloud data for altimeter loss 
PC [x] = utm_n
PC [y] = utm_e
PC [z] = depth + altimeter 
'''
df_sonar['pc_z'] = -1.0 * (df_sonar['Depth'] + df_sonar['ALTITUDE'])
df_pc_np = df_sonar[['Easting','Northing','pc_z']].to_numpy()
# Save the NumPy array to an .npy file
np.save(os.path.join(save_path, 'PC.npy'), df_pc_np)
df_pc = df_sonar[['Easting','Northing','pc_z']]

min_e_sonar, max_e_sonar = df_pc['Easting'].min(), df_pc['Easting'].max()
min_n_sonar, max_n_sonar = df_pc['Northing'].min(), df_pc['Northing'].max()
min_d_sonar, max_d_sonar = df_pc['pc_z'].min(), df_pc['pc_z'].max()
print(f'(sonar) min and max Northing : {min_n_sonar}, {max_n_sonar}, Easting : {min_e_sonar}, {max_e_sonar}, Depth : {min_d_sonar}, {max_d_sonar}')


visualize_pc(df_pc_np)

''' For 3D '''
fig, ax = plt.subplots(1, 1, figsize=(7, 6), subplot_kw={'projection': '3d'})
# ax.plot_surface(X_grid, Y_grid, map, color='white', edgecolor='grey', alpha=0.2)  # 'viridis' is an example colormap
# visualize the point cloud altimeter
ax.plot(df_pc_np[:, 0], df_pc_np[:, 1], df_pc_np[:, 2], '-', linewidth=3,
        label='Trajectory',
        color='black', alpha=0.5)  # 'o-' for markers and lines
for pose in poses_sonar:
    # plot_pose3_on_axes(ax, pose, axis_length=1.0)
    origin = pose[:3, 3]
    origin[2] = -1.0 * origin[2]
    R = pose[:3, :3]

    # Extract local axes
    x_axis = R[:, 0]
    y_axis = R[:, 1]
    z_axis = R[:, 2]

    # Draw arrows
    ax.quiver(*origin, *x_axis, length=1.0, color='r')
    ax.quiver(*origin, *y_axis, length=1.0, color='g')
    ax.quiver(*origin, *z_axis, length=1.0, color='b')

# Add labels and title
ax.set_xlabel('Easting (meters)')
ax.set_ylabel('Northing (meters)')
ax.set_title('UTM Coordinate Plot')
ax.set_aspect("equal", adjustable='box')  # optional—nice for maps
ax.zaxis.set_major_locator(MultipleLocator(2))

# Add a grid for better readability
ax.grid(True)
ax.legend()
plt.show()


import glob

imgs =  glob.glob( os.path.join(data_root,image_folder,'*.png'))
fls_pkl_root =  os.path.join(save_path, "Data")
if not os.path.exists(fls_pkl_root):
    os.makedirs(fls_pkl_root)
print(df_sonar.columns)

matplotlib.use('TkAgg')
# Enable interactive mode
plt.ion()
fig, ax = plt.subplots()

for index, row in df_sonar.iterrows():
    pose = euler_to_se3(row.Easting, row.Northing, -1.0 * row.Depth, row.Roll, row.Pitch, row.Heading)
    img_path = os.path.join(os.path.join(data_root,image_folder), row.IMG_FILENAME)
    img_base_name = os.path.basename(img_path)
    print(f"pickling {img_base_name}")
    # Open the image
    img = Image.open(img_path)
    np_img = np.array(img)
    pkl = {"ImagingSonar": np_img, "PoseSensor": pose}
    with open(os.path.join(fls_pkl_root, os.path.basename(img_path)[:-4]+'.pkl'), 'wb') as f:
        pickle.dump(pkl, f)
    if index == 0:
        im = ax.imshow(img)
    else:
        im.set_data(img)
    ax.set_title(f"Displaying: {img_base_name}")
    fig.canvas.draw()
    fig.canvas.flush_events()
    time.sleep(0.01)  # Pause for 1 second

# Disable interactive mode (optional)
plt.ioff()

