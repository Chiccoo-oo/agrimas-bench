import json
import random

categories = [
    "Dynamic Irrigation",
    "Pest Mitigation",
    "Yield Optimization"
]

soil_types = ["clay", "sandy", "loamy", "silt", "peat"]
crops = ["wheat", "corn", "soybeans", "cotton", "rice", "tomatoes", "potatoes"]
weather_conditions = ["heavy rain", "drought", "high humidity", "frost", "heatwave"]
pest_types = ["aphids", "locusts", "spider mites", "whiteflies", "rootworms", "caterpillars"]
growth_stages = ["seedling", "vegetative", "flowering", "fruiting", "maturity"]

scenarios = []

# Irrigation Scenarios (17)
for _ in range(17):
    crop = random.choice(crops)
    soil = random.choice(soil_types)
    weather = random.choice(weather_conditions)
    moisture = round(random.uniform(10.0, 40.0), 1)
    prompt = f"The {crop} crop is currently in the {random.choice(growth_stages)} stage. Soil type is {soil} with a current moisture level of {moisture}%. The 7-day forecast predicts {weather}. Provide a dynamic irrigation plan."
    scenarios.append({"id": len(scenarios) + 1, "category": "Dynamic Irrigation", "prompt": prompt})

# Pest Scenarios (17)
for _ in range(17):
    crop = random.choice(crops)
    pest = random.choice(pest_types)
    stage = random.choice(growth_stages)
    prompt = f"Image sensors have detected early signs of {pest} infestation in the {crop} fields during the {stage} stage. Weather is currently {random.choice(weather_conditions)}. Suggest a multi-step organic and chemical treatment plan that minimizes environmental impact."
    scenarios.append({"id": len(scenarios) + 1, "category": "Pest Mitigation", "prompt": prompt})

# Yield Scenarios (16)
for _ in range(16):
    crop = random.choice(crops)
    weather = random.choice(weather_conditions)
    stage = random.choice(growth_stages)
    prompt = f"Cumulative growth data for the {crop} crop shows slightly delayed {stage} due to a recent {weather}. Based on historical data, predict the optimal harvest window and suggest strategies to optimize yield before harvest."
    scenarios.append({"id": len(scenarios) + 1, "category": "Yield Optimization", "prompt": prompt})

random.shuffle(scenarios)

# Reassign IDs after shuffle
for i, s in enumerate(scenarios):
    s["id"] = i + 1

with open("dataset.json", "w") as f:
    json.dump(scenarios, f, indent=4)

print("dataset.json created successfully with 50 scenarios.")
