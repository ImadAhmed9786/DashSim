"""ASAM OpenSCENARIO 1.2 (.xosc) exporter for replayable CARLA / ADAS failure cases."""

from __future__ import annotations

from pathlib import Path
from xml.dom import minidom
from xml.etree import ElementTree as ET

from dashsim.models import AdversarialVariation


def export_openscenario(
    variation: AdversarialVariation,
    opendrive_filename: str,
    out_path: Path,
    ego_speed_kmh: float = 48.0,
) -> Path:
    """Generates a deterministic, replayable ASAM OpenSCENARIO 1.2 XML file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    root = ET.Element("OpenSCENARIO")
    ET.SubElement(
        root,
        "FileHeader",
        {
            "revMajor": "1",
            "revMinor": "2",
            "date": "2026-12-08T19:00:00",
            "description": f"DashSim Adversarial Edge Case #{variation.variation_id} ({variation.archetype})",
            "author": "DashSim-MARL",
        },
    )

    param_decls = ET.SubElement(root, "ParameterDeclarations")
    ET.SubElement(param_decls, "ParameterDeclaration", {"name": "EgoSpeedMps", "parameterType": "double", "value": f"{ego_speed_kmh / 3.6:.2f}"})
    ET.SubElement(param_decls, "ParameterDeclaration", {"name": "RainIntensity", "parameterType": "double", "value": f"{variation.rain_intensity:.2f}"})

    catalogs = ET.SubElement(root, "CatalogLocations")
    ET.SubElement(catalogs, "VehicleCatalog").append(ET.Element("Directory", {"path": "Catalogs/Vehicles"}))

    road_net = ET.SubElement(root, "RoadNetwork")
    ET.SubElement(road_net, "LogicFile", {"filepath": opendrive_filename})

    entities = ET.SubElement(root, "Entities")
    # Ego
    ego_ent = ET.SubElement(entities, "ScenarioObject", {"name": "EgoVehicle"})
    ego_veh = ET.SubElement(ego_ent, "Vehicle", {"name": "vehicle.tesla.model3", "vehicleCategory": "car"})
    ET.SubElement(ego_veh, "BoundingBox").append(ET.Element("Dimensions", {"width": "1.9", "length": "4.7", "height": "1.45"}))
    ET.SubElement(ego_veh, "Performance", {"maxSpeed": "45.0", "maxAcceleration": "6.0", "maxDeceleration": "9.0"})

    # Primary Adversary
    adv_ent = ET.SubElement(entities, "ScenarioObject", {"name": "IndianAdversary"})
    cat = "pedestrian" if variation.primary_adversary_class == "pedestrian" else (
        "motorbike" if variation.primary_adversary_class == "two_wheeler" else "car"
    )
    if cat == "pedestrian":
        ET.SubElement(adv_ent, "Pedestrian", {"model": "walker.pedestrian.0001", "mass": "70.0", "name": "pedestrian_01", "pedestrianCategory": "pedestrian"})
    else:
        adv_veh = ET.SubElement(adv_ent, "Vehicle", {"name": f"dashsim.{variation.primary_adversary_class}", "vehicleCategory": cat})
        ET.SubElement(adv_veh, "BoundingBox").append(ET.Element("Dimensions", {"width": "1.4", "length": "2.65", "height": "1.65"}))
        ET.SubElement(adv_veh, "Performance", {"maxSpeed": "20.0", "maxAcceleration": "4.5", "maxDeceleration": "7.5"})

    # Optional blind-spot scooter
    if variation.blind_spot_scooter:
        scoot_ent = ET.SubElement(entities, "ScenarioObject", {"name": "BlindSpotScooter"})
        scoot_veh = ET.SubElement(scoot_ent, "Vehicle", {"name": "vehicle.kawasaki.ninja", "vehicleCategory": "motorbike"})
        ET.SubElement(scoot_veh, "BoundingBox").append(ET.Element("Dimensions", {"width": "0.8", "length": "2.0", "height": "1.45"}))

    storyboard = ET.SubElement(root, "Storyboard")
    init = ET.SubElement(storyboard, "Init")
    actions = ET.SubElement(init, "Actions")

    # Environment (Rain + Dim Streetlights)
    global_act = ET.SubElement(actions, "GlobalAction")
    env_action = ET.SubElement(global_act, "EnvironmentAction")
    env = ET.SubElement(env_action, "Environment", {"name": "IndianMonsoonNight"})
    sun_elev = max(0.02, 0.45 * (1.0 - variation.streetlight_dimming))
    ET.SubElement(env, "TimeOfDay", {"animation": "false", "dateTime": "2026-12-08T19:45:00"})
    weather = ET.SubElement(env, "Weather", {"cloudState": "rainy" if variation.rain_intensity > 0.35 else "overcast"})
    ET.SubElement(weather, "Sun", {"intensity": f"{10000 * sun_elev:.0f}", "azimuth": "1.2", "elevation": f"{sun_elev:.2f}"})
    ET.SubElement(weather, "Precipitation", {"precipitationType": "rain" if variation.rain_intensity > 0.2 else "dry", "intensity": f"{variation.rain_intensity:.2f}"})
    ET.SubElement(env, "RoadCondition", {"frictionScaleFactor": f"{variation.asphalt_friction_mu / 0.85:.2f}"})

    # Ego Initial State
    ego_priv = ET.SubElement(actions, "Private", {"entityRef": "EgoVehicle"})
    ego_long = ET.SubElement(ET.SubElement(ego_priv, "PrivateAction"), "LongitudinalAction")
    ET.SubElement(ego_long, "SpeedAction")
    ego_tp = ET.SubElement(ET.SubElement(ego_priv, "PrivateAction"), "TeleportAction")
    ET.SubElement(ET.SubElement(ego_tp, "Position"), "LanePosition", {"roadId": "1", "laneId": "2", "offset": "0.0", "s": "10.0"})

    # Adversary Initial State & Cut-in Story
    adv_priv = ET.SubElement(actions, "Private", {"entityRef": "IndianAdversary"})
    adv_tp = ET.SubElement(ET.SubElement(adv_priv, "PrivateAction"), "TeleportAction")
    ET.SubElement(
        ET.SubElement(adv_tp, "Position"),
        "LanePosition",
        {"roadId": "1", "laneId": "1", "offset": "0.0", "s": f"{10.0 + variation.cut_in_distance_m:.2f}"},
    )

    story = ET.SubElement(storyboard, "Story", {"name": "IndianChaosStory"})
    act = ET.SubElement(story, "Act", {"name": f"Act_{variation.archetype}"})
    mg = ET.SubElement(act, "ManeuverGroup", {"maximumExecutionCount": "1", "name": "AdversaryCutInGroup"})
    actors = ET.SubElement(mg, "Actors", {"selectTriggeringEntities": "false"})
    ET.SubElement(actors, "EntityRef", {"entityRef": "IndianAdversary"})
    maneuver = ET.SubElement(mg, "Maneuver", {"name": "CutInManeuver"})
    event = ET.SubElement(maneuver, "Event", {"name": "ExecuteCutIn", "priority": "overwrite"})
    action = ET.SubElement(event, "Action", {"name": "LaneChangeAction"})
    lat_parent = ET.SubElement(ET.SubElement(action, "PrivateAction"), "LateralAction")
    lat_act = ET.SubElement(lat_parent, "LaneChangeAction")
    ET.SubElement(
        lat_act,
        "LaneChangeActionDynamics",
        {"dynamicsShape": "sinusoidal", "value": f"{max(0.8, 3.4 / max(0.5, variation.cut_in_lateral_speed_mps)):.2f}", "dynamicsDimension": "time"},
    )
    ET.SubElement(ET.SubElement(lat_act, "LaneChangeTarget"), "AbsoluteTargetLane", {"value": "2"})

    rough = ET.tostring(root, encoding="utf-8")
    out_path.write_text(minidom.parseString(rough).toprettyxml(indent="  "), encoding="utf-8")
    return out_path
