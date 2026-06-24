#!/usr/bin/env python3
"""
CORELI: Module for placing a single fully specified part on the grid.

This module provides functionality to:
1. Extract part information from instructions
2. Determine optimal placement locations for parts
"""

import json
import logging
import time
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TypeVar, Union, cast

# Type variable for the timing decorator
T = TypeVar("T", bound=Callable)


def timing_decorator(func: T) -> T:
    """
    Decorator to measure and print the execution time of a function.

    Args:
        func: The function to be timed

    Returns:
        Wrapped function that prints timing information
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        elapsed_time = end_time - start_time
        logger.info(
            f"Function '{func.__name__}' executed in {elapsed_time:.2f} seconds"
        )
        return result

    return cast(T, wrapper)


import ollama
from best_prompts import INSTRUCTION_PARSER_PROMPT, LOCATOR_PROMPT
from tqdm import tqdm
from uniform_bridge import (
    incontext_examples as bridge_incontext_examples,
)
from uniform_bridge import (
    key_points as bridge_key_points,
)
from uniform_bridge import (
    output_format_json_template as bridge_output_format_json_template,
)
from uniform_bridge import (
    part_occupancy_descriptions as bridge_part_occupancy_descriptions,
)
from uniform_simple import (
    incontext_examples as simple_incontext_examples,
)
from uniform_simple import (
    key_points as simple_key_points,
)
from uniform_simple import (
    output_format_json_template as simple_output_format_json_template,
)
from uniform_simple import (
    part_occupancy_descriptions as simple_part_occupancy_descriptions,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class Config:
    """Configuration parameters for the CORELI system."""

    model_name: str = "llama3.1:8b"
    temperature: float = 0.0
    seed: int = 12345
    base_path: Path = Path(
        "/Users/swarnadeep/Riju/Code/academic/Co-Coreli/Honest-Coreli/clean_code/"
    )

    @property
    def input_path(self) -> Path:
        """Path to the input data file."""
        return self.base_path / "data/Task-1/i-data/single_fully_specified_data.json"

    @property
    def output_path_parts(self) -> Path:
        """Path to the output file for parts data."""
        return (
            self.base_path
            / "data/Task-1/o_data/single_fully_specified_data_parts_2.json"
        )

    @property
    def output_path_locations(self) -> Path:
        """Path to the output file for location data."""
        return (
            self.base_path
            / "data/Task-1/o_data/single_fully_specified_data_locations_2.json"
        )


class LLMClient:
    """Client for interacting with the LLM API."""

    def __init__(self, config: Config):
        """
        Initialize the LLM client.

        Args:
            config: Configuration parameters
        """
        self.config = config

    @timing_decorator
    def get_response(self, user_instruction: str, prompt: str) -> Dict[str, Any]:
        """
        Get a response from the LLM.

        Args:
            user_instruction: The instruction to process
            prompt: The system prompt to use

        Returns:
            Parsed JSON response or raw output if parsing fails
        """
        response_content = None
        try:
            response = ollama.chat(
                model=self.config.model_name,
                messages=[
                    {"role": "user", "content": prompt},
                    {"role": "user", "content": user_instruction},
                ],
                format="json",
                options={
                    "temperature": self.config.temperature,
                    "seed": self.config.seed,
                },
            )

            response_content = response["message"]["content"]
            return json.loads(response_content)
        except json.JSONDecodeError:
            logger.warning("Failed to parse JSON response, returning raw output")
            return response_content
        except Exception as e:
            logger.error(f"Error getting LLM response: {str(e)}")
            raise


class PartExtractor:
    """Extracts part information from instructions."""

    def __init__(self, llm_client: LLMClient):
        """
        Initialize the part extractor.

        Args:
            llm_client: LLM client for API calls
        """
        self.llm_client = llm_client

    @timing_decorator
    def extract_parts(self, input_path: Path, output_path: Path) -> None:
        """
        Extract parts from instructions in the input file and save to output file.

        Args:
            input_path: Path to input JSON file
            output_path: Path to output JSON file
        """
        try:
            with open(input_path, "r") as f:
                data = json.load(f)

            output_data = {}
            logger.info(f"Extracting parts from {len(data)} instructions")

            for key in tqdm(data.keys(), desc="Extracting parts"):
                instruction = data[key]["Instruction"]
                output = self.llm_client.get_response(
                    user_instruction=instruction, prompt=INSTRUCTION_PARSER_PROMPT
                )

                output_data[key] = {
                    "Actor": data[key]["Actor"],
                    "Instruction": data[key]["Instruction"],
                    "Output": output,
                }

            with open(output_path, "w") as f:
                json.dump(output_data, f, indent=4)

            logger.info(f"Parts extraction complete. Results saved to {output_path}")

        except Exception as e:
            logger.error(f"Error extracting parts: {str(e)}")
            raise


class LocationFinder:
    """Determines optimal placement locations for parts."""

    def __init__(self, llm_client: LLMClient):
        """
        Initialize the location finder.

        Args:
            llm_client: LLM client for API calls
        """
        self.llm_client = llm_client

    def _get_formatted_prompt(self, part_type: str) -> str:
        """
        Get the formatted prompt based on part type.

        Args:
            part_type: Type of part ('bridge' or other)

        Returns:
            Formatted prompt string
        """
        if part_type == "bridge":
            return LOCATOR_PROMPT.format(
                output_format_json_template=bridge_output_format_json_template,
                key_points=bridge_key_points,
                part_occupancy_descriptions=bridge_part_occupancy_descriptions,
                incontext_examples=bridge_incontext_examples,
            )
        else:
            return LOCATOR_PROMPT.format(
                output_format_json_template=simple_output_format_json_template,
                key_points=simple_key_points,
                part_occupancy_descriptions=simple_part_occupancy_descriptions,
                incontext_examples=simple_incontext_examples,
            )

    @timing_decorator
    def find_locations(
        self, gold_data_path: Path, parts_data_path: Path, output_path: Path
    ) -> None:
        """
        Find placement locations for parts and save to output file.

        Args:
            gold_data_path: Path to gold standard data
            parts_data_path: Path to parts data
            output_path: Path to output file
        """
        try:
            with open(gold_data_path, "r") as f:
                gold_data = json.load(f)

            with open(parts_data_path, "r") as f:
                parts_data = json.load(f)

            all_placement_locations = []
            logger.info(f"Finding locations for {len(parts_data)} parts")

            for i, key in enumerate(tqdm(parts_data.keys(), desc="Finding locations")):
                instruction = parts_data[key]["Instruction"]
                part_to_place = parts_data[key]["Output"]["parts"][0]["target_part"][
                    "type"
                ]

                formatted_prompt = self._get_formatted_prompt(part_to_place)
                location_output = self.llm_client.get_response(
                    user_instruction=instruction, prompt=formatted_prompt
                )

                all_placement_locations.append(
                    {
                        "instruction": instruction,
                        "gold_prediction": gold_data[str(i)]["gold"]
                        if str(i) in gold_data
                        else None,
                        "predicted_location": location_output,
                    }
                )

            indexed_placement_locations = {
                f"instruction_{i}": placement_location
                for i, placement_location in enumerate(all_placement_locations)
            }

            with open(output_path, "w") as f:
                json.dump(indexed_placement_locations, f, indent=4)

            logger.info(f"Location finding complete. Results saved to {output_path}")

        except Exception as e:
            logger.error(f"Error finding locations: {str(e)}")
            raise


class CoreliPipeline:
    """Main pipeline for the CORELI system."""

    def __init__(self, config: Optional[Config] = None):
        """
        Initialize the CORELI pipeline.

        Args:
            config: Configuration parameters (optional)
        """
        self.config = config or Config()
        self.llm_client = LLMClient(self.config)
        self.part_extractor = PartExtractor(self.llm_client)
        self.location_finder = LocationFinder(self.llm_client)

    @timing_decorator
    def extract_parts(self) -> None:
        """Extract parts from instructions."""
        self.part_extractor.extract_parts(
            input_path=self.config.input_path, output_path=self.config.output_path_parts
        )

    @timing_decorator
    def find_locations(self) -> None:
        """Find placement locations for parts."""
        self.location_finder.find_locations(
            gold_data_path=self.config.input_path,
            parts_data_path=self.config.output_path_parts,
            output_path=self.config.output_path_locations,
        )

    def run_full_pipeline(self) -> None:
        """Run the complete CORELI pipeline."""
        logger.info("Starting CORELI pipeline")
        start_time = time.time()

        self.extract_parts()
        self.find_locations()

        end_time = time.time()
        total_elapsed_time = end_time - start_time
        logger.info(
            f"CORELI pipeline completed successfully in {total_elapsed_time:.2f} seconds"
        )


def main() -> None:
    """Main entry point for the script."""
    start_time = time.time()

    config = Config()
    pipeline = CoreliPipeline(config)

    # Uncomment the desired operation
    # pipeline.extract_parts()
    # pipeline.find_locations()
    pipeline.run_full_pipeline()

    end_time = time.time()
    total_runtime = end_time - start_time
    print(f"\nTotal script runtime: {total_runtime:.2f} seconds")


if __name__ == "__main__":
    # Total script runtime: 138.32 seconds
    main()
