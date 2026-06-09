#%%
from config import PROJECT_FOLDER
project_path = PROJECT_FOLDER
#add nbt directory to path
import sys
from shapely.geometry import Polygon, MultiPolygon
import json
import matplotlib.pyplot as plt
import mne
import numpy as np
import numpy as np
from scipy.stats import ttest_rel
from statsmodels.stats.multitest import multipletests
from mne_connectivity.viz import plot_connectivity_circle
from FC.roi_labels import network_labels, network_labels_form, roi_label
# Additional imports for statistical testing
from scipy.io import loadmat
from shapely.ops import cascaded_union, polygonize
import shapely.geometry as geometry
from descartes import PolygonPatch
from scipy.spatial import Delaunay
import math
import json
import sys

from mne.viz import circular_layout



def plot_circular_graph_better(connectivity_matrix, roi_labels, network_labels, title="Circular Connectivity Graph", n_lines = 300, vmin = None, vmax = None, colormap = 'Reds', node_names = network_labels_form , plot_roi_names = False):
    """
    Plots a circular connectivity graph using MNE's plot_connectivity_circle.
    
    Parameters:
    - connectivity_matrix: 2D numpy array with connectivity values.
    - roi_labels: List of region of interest labels.
    - network_labels: List of corresponding network labels for color coding.
    - title: Title of the graph.
    """
    # Define unique networks and assign colors
    unique_networks = list(set(network_labels))
    network_colors = plt.cm.tab10(np.linspace(0, 1, len(unique_networks)))
    
    # approximate “Yeo‐7” colors
    color_dict = {
        'SM':  '#56B4E9',  # Somato-motor (blue)
        'SVA': "#EC0DE4",  # Salience/Ventral Attention (magenta)
        'C':   "#E97610",  # Control (orange)
        'V':   '#762A83',  # Visual (purple)
        'D':   "#E20707",  # Default (reddish)
        'L':   "#D2EF11",  # Limbic (yellow)
        'DA':  '#009E73',  # Dorsal Attention (green)
    }

    # Assigng colors to regions based on network
    node_colors = [color_dict[network] for network in network_labels]

    lh_labels = roi_labels[:50]
    rh_labels = roi_labels[50:]

    node_order = list()
    node_order.extend(lh_labels[::-1])  # reverse the order
    node_order.extend(rh_labels)

    node_angles = mne.viz.circular_layout(roi_labels, node_order, start_pos=90, group_boundaries=[0, len(roi_labels) / 2])

    # Plot the circular graph
    fig, ax = plt.subplots(figsize=(5.5, 5.5), subplot_kw={'projection': 'polar'}, dpi = 300)
    if plot_roi_names: 
        node_names = [label.split('-')[0] for label in roi_labels]
    plot_connectivity_circle(
        ax=ax,
        con=connectivity_matrix,
        node_names=node_names,
        #node_names=network_labels_form,
        node_colors=node_colors,
        node_angles=node_angles,
        n_lines= n_lines,
        title=title,
        show=True, facecolor= 'white', textcolor='black', node_edgecolor='white', 
        colormap=colormap, 
        colorbar_pos = (0.3,0.5),
        vmin=vmin,
        vmax=vmax
    )

def plot_polygon(ax, polygon, col, alpha=1, edge_width=1.5):
    patch = PolygonPatch(
        polygon,
        fc=col,
        ec='#000000',           # edge color (black)
        linewidth=edge_width,   # <-- this controls border thickness
        fill=True,
        zorder=-1,
        alpha=alpha
    )
    ax.add_patch(patch)
    return patch  

#code from https://gist.github.com/dwyerk/10561690
def alpha_shape(points, alpha):
    """
    Compute the alpha shape (concave hull) of a set of points.

    @param points: Iterable container of points.
    @param alpha: alpha value to influence the gooeyness of the border. Smaller
                  numbers don't fall inward as much as larger numbers. Too large,
                  and you lose everything!
    """
    if len(points) < 4:
        # When you have a triangle, there is no sense in computing an alpha
        # shape.
        return geometry.MultiPoint(list(points)).convex_hull

    def add_edge(edges, edge_points, coords, i, j):
        """Add a line between the i-th and j-th points, if not in the list already"""
        if (i, j) in edges or (j, i) in edges:
            # already added
            return
        edges.add( (i, j) )
        edge_points.append(coords[ [i, j] ])

    coords = np.array([point.coords[0] for point in points])

    tri = Delaunay(coords)
    edges = set()
    edge_points = []
    # loop over triangles:
    # ia, ib, ic = indices of corner points of the triangle
    for ia, ib, ic in tri.simplices:
        pa = coords[ia]
        pb = coords[ib]
        pc = coords[ic]

        # Lengths of sides of triangle
        a = math.sqrt((pa[0]-pb[0])**2 + (pa[1]-pb[1])**2)
        b = math.sqrt((pb[0]-pc[0])**2 + (pb[1]-pc[1])**2)
        c = math.sqrt((pc[0]-pa[0])**2 + (pc[1]-pa[1])**2)

        # Semiperimeter of triangle
        s = (a + b + c)/2.0

        # Area of triangle by Heron's formula
        area = math.sqrt(s*(s-a)*(s-b)*(s-c))
        circum_r = a*b*c/(4.0*area)

        # Here's the radius filter.
        #print circum_r
        if circum_r < 1.0/alpha:
            add_edge(edges, edge_points, coords, ia, ib)
            add_edge(edges, edge_points, coords, ib, ic)
            add_edge(edges, edge_points, coords, ic, ia)

    m = geometry.MultiLineString(edge_points)
    triangles = list(polygonize(m))
    return cascaded_union(triangles), edge_points

#this loads a file of vertices
def identify_boundary_polygons(filename_to_load, axs):
    patch_data = loadmat(filename_to_load)

    colors = patch_data['color']
    labels = patch_data['labels']
    x = patch_data['x'][0]
    y = patch_data['y'][0]
    vno = patch_data['vno'][0]
    labels = labels[vno]
    region_names = [regions[0][0] for regions in patch_data['region_names']]

    if 'lh' in filename_to_load:
        hemisphere = 'lh'
    else:
        hemisphere = 'rh'

    coordinates_max = 100
    percentage_gap = 0.06

    if hemisphere=='lh':
        #flip coordinates of left hemisphere vertices, to correct orientation
        x = -x
        y = -y

        #subtract 3 to 
        x=(x-np.min(x))/(np.max(x)-np.min(x))*coordinates_max-coordinates_max-(percentage_gap/2)*coordinates_max
        y=(y-np.min(y))/(np.max(y)-np.min(y))*coordinates_max
    else:
        x=(x-np.min(x))/(np.max(x)-np.min(x))*coordinates_max+(percentage_gap/2)*coordinates_max
        y=(y-np.min(y))/(np.max(y)-np.min(y))*coordinates_max

    #dictionary of polygons, where the name is the name of the region
    polygons = {}

    for i in range(np.shape(colors)[0]):
        #add hemisphere name to each region
        region_name = region_names[i]+'-'+hemisphere

        #skip the first 1 indices from this map
        if i<1:
            continue

        sel_indices = np.where(labels==colors[i,4])[0]
        color = colors[i,0:3]/255

        points = np.column_stack((x[sel_indices],y[sel_indices]))

        if np.shape(points)[0]>0:
            points_l = []
            for line in range(np.shape(points)[0]):
                points_l.append( geometry.Point( points[line,0] , points[line,1] ) )

            point_collection = geometry.MultiPoint(points_l)

            #alpha value is hardcoded for this range of coordinate values...
            concave_hull, edge_points = alpha_shape(points_l, alpha=0.5)

            polygons[region_name]=concave_hull
            print(concave_hull)

            #plot the vertices
            axs[0].scatter(x[sel_indices],y[sel_indices],color=color,s=0.5)
            #plot the polygons
            plot_polygon(axs[1],concave_hull,color)

    return polygons


def polygon_color(filename_to_load):
    patch_data = loadmat(filename_to_load)

    colors = patch_data['color']
    region_names = [regions[0][0] for regions in patch_data['region_names']]

    if 'lh' in filename_to_load:
        hemisphere = 'lh'
    else:
        hemisphere = 'rh'

    #dictionary of polygons, where the name is the name of the region
    polygons = {}

    for i in range(np.shape(colors)[0]):
        region_name = region_names[i]+'-'+hemisphere
        color = colors[i,0:3]/255
        polygons[region_name]=color

    return polygons

#make dictionary conatining polygons from both hemispheres

def load_polygons_from_json(path):
    with open(path, 'r') as f:
        data = json.load(f)

    polys = {}
    for name, geom in data.items():
        if geom['type'] == 'Polygon':
            coords = list(zip(geom['x'], geom['y']))
            polys[name] = Polygon(coords)
        elif geom['type'] == 'MultiPolygon':
            parts = []
            for child in geom['children_polygons']:
                c = list(zip(child['x'], child['y']))
                parts.append(Polygon(c))
            polys[name] = MultiPolygon(parts)
    return polys


def plot_flatmap_connectivity(polygons, significant_edges, roi_label_map, plot_ROI_names = False):

    region_centroids = {
        name: poly.representative_point()  # or poly.representative_point()
        for name, poly in polygons.items()
    }

    color_lh = polygon_color('../freesurfer/Schafer_Yeo7_patch_data_lh.mat')
    color_rh = polygon_color('../freesurfer/Schafer_Yeo7_patch_data_rh.mat')
    colors_dict = color_lh.copy()
    colors_dict.update(color_rh)

    fig, axs = plt.subplots(1, 1, figsize=(8, 6), dpi = 300)

    for region, poly in polygons.items():
        plot_polygon(ax = axs, polygon = poly, col = colors_dict[region], alpha = 0.3, edge_width=1)

    # Set upper triangle (excluding diagonal) to False to avoid duplicates
    significant_edges = np.tril(significant_edges, k=-1)
    #Get indices of True values (significant connections)
    i_indices, j_indices = np.where(significant_edges)


    significant_pairs = []
    involved_rois = set()
    for i, j in zip(i_indices, j_indices):
        roi1 = roi_label[i]
        roi2 = roi_label[j]
        final_roi1 = roi_label_map.get(roi1, roi1)
        final_roi2 = roi_label_map.get(roi2, roi2)
        significant_pairs.append((final_roi1, final_roi2))
        involved_rois.update([roi1, roi2])

        p1 = region_centroids[final_roi1]
        p2 = region_centroids[final_roi2]
        if significant_edges[i, j] > 0:
            color = 'red'
        else:
            color = 'blue'
        axs.plot(
            [p1.x, p2.x],
            [p1.y, p2.y],
            color = color,
            linewidth=2,
            alpha=0.8,
        )

    '''
    for pair in significant_pairs:
    # then draw the connection
        p1 = region_centroids[pair[0]]
        p2 = region_centroids[pair[1]]
        if significant_edges[pair[0], pair[1]] > 0:
            color = 'red'
        else:
            color = 'blue'
        axs.plot(
            [p1.x, p2.x],
            [p1.y, p2.y],
            color = color,
            linewidth=2,
            alpha=0.8,
        )
    '''
    if plot_ROI_names:
        for roi_name in involved_rois:
            mapped_name = roi_label_map.get(roi_name, roi_name)
            if mapped_name in region_centroids:
                point = region_centroids[mapped_name]
                name = roi_name.split('-')[0]
                axs.text(point.x, point.y, name, fontsize=10,
                        ha='center', va='center', color='black')

    # copy limits from ax0 (you don’t actually plot anything on ax0, 
    # but you could hard-code these or re-use the original figure’s limits)
    axs.set_xlim(-110, 110)
    axs.set_ylim(-10, 110)
    axs.axis('off')
    #plt.savefig('./images/flat_TRY.svg')
    plt.show()


def plot_cNBS(t_map, p_map, h_map, network_names, band, alpha=0.0001):
    """
    Circular + heatmap visualization of cNBS results.
    """
    C = len(network_names)
    iu, ju = np.triu_indices(C, k=1)

    # 1) Prepare circular connectivity matrix (only significant edges)
    con = np.zeros_like(t_map)
    con[h_map] = t_map[h_map]

    # Define unique networks and assign colors
    network_names_no_suffix = [roi.split('_')[0] for roi in network_names]  # remove hemisphere suffix
    unique_networks = list(set(network_names_no_suffix))
    print(f"Unique networks: {unique_networks}")

    # approximate “Yeo‐7” colors
    network_colors = {
        'SM':  '#56B4E9',  # Somato-motor (blue)
        'SVA': "#EC0DE4",  # Salience/Ventral Attention (magenta)
        'C':   "#E97610",  # Control (orange)
        'V':   '#762A83',  # Visual (purple)
        'D':   "#E20707",  # Default (reddish)
        'L':   "#D2EF11",  # Limbic (yellow)
        'DA':  '#009E73',  # Dorsal Attention (green)
    }

    colors = [network_colors[n] for n in unique_networks]

    color_dict = {net: colors[i] for i, net in enumerate(unique_networks)}

    # Assign colors to regions based on network
    node_colors = [color_dict[network] for network in network_names_no_suffix]
    
    lh_labels = network_names[:7]
    rh_labels = network_names[7:]

    node_order = list()
    node_order.extend(lh_labels[::-1])  # reverse the order
    node_order.extend(rh_labels)


    angles = circular_layout(network_names,
                              node_order=node_order,
                              start_pos=90,
                              group_boundaries=[0, len(network_names) / 2])

    # create a figure with two subplots: one polar, one cartesian
    fig = plt.figure(figsize=(12, 5), dpi=150)
    # ---- Polar subplot for the circle ----
    ax0 = fig.add_subplot(1, 2, 1, projection='polar')
    plot_connectivity_circle(
        con,
        node_names=network_names,
        node_angles=angles,
        node_colors=node_colors,
        colormap='RdBu_r',
        vmin=-abs(con).max(),
        vmax=abs(con).max(),
        show=True, facecolor= 'white', textcolor='black', node_edgecolor='white', 
        colorbar=True,
        title=f"{band} - ( p < {alpha})",
        fig=fig, ax=ax0
    )

    # ---- Cartesian subplot for the heatmap ----
    ax1 = fig.add_subplot(1, 2, 2)
    lower = np.tril_indices(C, k=-1)
    disp = np.full((C, C), np.nan)
    disp[lower] = p_map[lower]
    im = ax1.imshow(
        disp,
        cmap='viridis_r',
        vmin=0, vmax=alpha,
        aspect='auto'
    )
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("FWER‐corrected p", rotation=270, labelpad=15)
    ax1.set_xticks(range(C))
    ax1.set_yticks(range(C))
    ax1.set_xticklabels(network_names, rotation=90)
    ax1.set_yticklabels(network_names)
    ax1.set_title(f"{band} cNBS p‐map")

    plt.tight_layout()
    plt.show()
