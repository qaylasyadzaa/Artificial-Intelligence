# ACO ALGORITHM

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
import random
import mplcursors  # For interactive annotations

# Set random seed for reproducibility
# random.seed(42)
# np.random.seed(42)

# Load dataset
file_path = "UK_Cities.csv"  # Adjust to your file location
df = pd.read_csv(file_path)

# Ensure columns are correctly split
if df.shape[1] == 1:  # If only one column, separator might not be detected
    df = df.iloc[:, 0].str.split(",", expand=True)
    df.columns = ["City", "Latitude", "Longitude", "Population"]

# Convert data types
df["Latitude"] = df["Latitude"].astype(float)
df["Longitude"] = df["Longitude"].astype(float)
df["Population"] = df["Population"].astype(int)

# Extract city names and coordinates
cities = df[['City', 'Latitude', 'Longitude']]
num_cities = len(cities)
coordinates = cities[['Latitude', 'Longitude']].values

# Calculate distance matrix
distance_matrix = cdist(coordinates, coordinates, metric='euclidean')

# ACO parameters
num_ants = 10
num_iterations = 100
evaporation_rate = 0.5
alpha = 1  # Pheromone weight
beta = 2   # Distance weight
pheromone = np.ones((num_cities, num_cities))

# Function to calculate route length
def route_length(route):
    return np.sum([distance_matrix[route[i], route[i+1]] for i in range(len(route)-1)])

# ACO main loop
best_route = None
best_distance = float('inf')

for _ in range(num_iterations):
    all_routes = []
    all_distances = []
    
    for _ in range(num_ants):
        visited = [random.randint(0, num_cities - 1)]
        while len(visited) < num_cities:
            current = visited[-1]
            probabilities = [
                (pheromone[current, j]*alpha) * ((1/distance_matrix[current, j])*beta) if j not in visited else 0
                for j in range(num_cities)
            ]
            next_city = np.random.choice(range(num_cities), p=np.array(probabilities)/np.sum(probabilities))
            visited.append(next_city)
        visited.append(visited[0])  # Return to start
        distance = route_length(visited)
        all_routes.append(visited)
        all_distances.append(distance)
        
        # Update pheromone trail
        for i in range(len(visited) - 1):
            pheromone[visited[i], visited[i+1]] += 1 / distance
    
    # Evaporate pheromone
    pheromone *= (1 - evaporation_rate)
    
    # Track best solution
    min_idx = np.argmin(all_distances)
    if all_distances[min_idx] < best_distance:
        best_distance = all_distances[min_idx]
        best_route = all_routes[min_idx]

# Visualization
plt.figure(figsize=(10, 6))
plt.style.use("ggplot")

# Plot best route
for i in range(len(best_route) - 1):
    city1, city2 = best_route[i], best_route[i+1]
    plt.plot(
        [coordinates[city1, 1], coordinates[city2, 1]],
        [coordinates[city1, 0], coordinates[city2, 0]],
        color='royalblue', linewidth=2, alpha=0.7, label='Route' if i == 0 else ""
    )

# Plot city points
scatter = plt.scatter(
    coordinates[:, 1], coordinates[:, 0],
    color='red', edgecolors='black', s=80, zorder=3, label='City'
)

# Highlight the starting city
start_city_index = best_route[0]
plt.scatter(
    coordinates[start_city_index, 1], coordinates[start_city_index, 0],
    color='green', edgecolors='black', s=100, zorder=4, label='Starting City'
)

# Add interactive annotations for city names
cursor = mplcursors.cursor(scatter, hover=True)
@cursor.connect("add")
def on_add(sel):
    index = sel.index
    sel.annotation.set_text(cities.iloc[index]['City'])
    sel.annotation.get_bbox_patch().set_facecolor('white')
    sel.annotation.get_bbox_patch().set_edgecolor('gray')

# Always display the name of the starting city
plt.annotate(
    cities.iloc[start_city_index]['City'],
    (coordinates[start_city_index, 1], coordinates[start_city_index, 0]),
    textcoords="offset points", xytext=(0,10), ha='center',
    fontsize=10, fontweight='bold', color='black',
    bbox=dict(facecolor='white', edgecolor='gray', boxstyle='round,pad=0.4'),
    zorder=6
)

# Display the name of one city per grid cell with a minimum distance
displayed_cities = []
min_distance = 0.7  # Adjust the minimum distance as needed

for i in range(num_cities):
    lat, lon = coordinates[i]
    too_close = False
    for (d_lat, d_lon) in displayed_cities:
        if np.sqrt((lat - d_lat)*2 + (lon - d_lon)*2) < min_distance:
            too_close = True
            break
    if not too_close:
        displayed_cities.append((lat, lon))
        plt.annotate(
            cities.iloc[i]['City'],
            (lon, lat),
            textcoords="offset points", xytext=(0,10), ha='center',
            fontsize=8, color='black',
            bbox=dict(facecolor='white', edgecolor='gray', boxstyle='round,pad=0.5')
        )

# Labels and title
plt.xlabel("Longitude", fontsize=12)
plt.ylabel("Latitude", fontsize=12)
plt.title("Best Route Found by ACO", fontsize=14, fontweight="bold")

plt.legend(loc='best')

# Format best path result
best_route_info = [f"{i} ({cities.iloc[i]['City']})" for i in best_route]  # Format index + city name
formatted_route = " → ".join(best_route_info)

# Dynamically calculate the maximum line length based on the figure size
fig_width_inch = plt.gcf().get_size_inches()[0]
dpi = plt.gcf().get_dpi()
max_line_length = int(fig_width_inch * dpi / 7)  # Adjust scaling factor to fit text on 2 lines

# Wrap the route text to fit within the calculated width
wrapped_route = "\n".join([formatted_route[i:i+max_line_length] for i in range(0, len(formatted_route), max_line_length)])
wrapped_route_lines = wrapped_route.split("\n")


# Format the result text
result_text = f"Best path:\n{wrapped_route}\nBest path length: {best_distance:.4f}"
print(result_text)

# Adjust the position of the text to avoid overlapping with the x-axis label
plt.subplots_adjust(bottom=0.3)  # Increase bottom margin to make space for the text

# Display the text at the bottom, ensuring it spans the width of the graph
plt.figtext(
    0.5, 0.03, result_text,  # Position the text slightly above the bottom (0.03)
    ha='center', fontsize=8, color='black',
    bbox=dict(facecolor='white', alpha=0.7, edgecolor='gray', boxstyle='square,pad=0.5')  # Use square box for full width
)

plt.show()