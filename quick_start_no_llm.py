#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ProSim Quick Start Script (No LLM Required)
==========================================
This script demonstrates how to:
1. Load the ProSim dataset
2. Visualize scenes and agents
3. Access different control conditions (goal, motion tags, drag points)

Run from the project root: python quick_start_no_llm.py
"""

import sys
import os

# Add project path
sys.path.append(os.path.join(os.path.dirname(__file__), 'prosim'))
os.chdir(os.path.dirname(__file__))

import torch
import numpy as np
from torch.utils.data import DataLoader

# Try importing prosim modules
try:
    from prosim.config.default import get_config
    from prosim.core.registry import registry
    print("✅ ProSim modules imported successfully!")
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("Please run 'bash install_local_env.sh' first to install dependencies.")
    sys.exit(1)


def main():
    print("\n" + "="*60)
    print("ProSim Quick Start Demo (No LLM)")
    print("="*60)
    
    # Step 1: Load configuration
    print("\n📋 Step 1: Loading configuration...")
    config_path = 'prosim_demo/cfg/no_text.yaml'
    
    if not os.path.exists(config_path):
        print(f"❌ Config file not found: {config_path}")
        return
    
    config = get_config(config_path, cluster='local')
    print(f"   Config loaded from: {config_path}")
    print(f"   Condition types: {config.PROMPT.CONDITION.TYPES}")
    
    # Step 2: Load dataset
    print("\n📦 Step 2: Loading dataset...")
    dataset = registry.get_dataset("prosim_imitation")(config, 'train')
    print(f"   Dataset size: {len(dataset)} samples")
    
    # Step 3: Create dataloader
    print("\n🔄 Step 3: Creating dataloader...")
    dataloader = DataLoader(
        dataset, 
        batch_size=1, 
        shuffle=True, 
        collate_fn=dataset.get_collate_fn(), 
        num_workers=0
    )
    
    # Step 4: Get a sample batch
    print("\n📊 Step 4: Loading sample batch...")
    for batch in dataloader:
        break
    
    print(f"   Batch loaded successfully!")
    
    # Step 5: Explore the batch data
    print("\n🔍 Step 5: Exploring batch data...")
    
    # Check available conditions
    print("\n   Available conditions:")
    if hasattr(batch, 'extras') and 'condition' in batch.extras:
        for cond_type in batch.extras['condition'].keys():
            print(f"   - {cond_type}")
    
    # Show motion tags if available
    if 'v_action_tag' in batch.extras['condition']:
        print("\n   📝 Sample Motion Tags:")
        v_action_str = batch.extras['condition']['v_action_tag']['caption_str']
        motion_tags = v_action_str.split(', ')[:5]  # Show first 5
        for tag in motion_tags:
            print(f"      {tag}")
        print(f"      ... ({len(v_action_str.split(', '))} total)")
    
    # Show goal info if available
    if 'goal' in batch.extras['condition']:
        print("\n   🎯 Goal Points:")
        goal_input = batch.extras['condition']['goal']['input']
        print(f"      Shape: {goal_input.shape}")
        print(f"      First 3 goals: {goal_input[0, :3, :].tolist()}")
    
    # Show agent info
    if hasattr(batch.extras, 'prompt') or 'prompt' in batch.extras:
        print("\n   🚗 Agent Information:")
        agent_ids = batch.extras['prompt']['motion_pred']['agent_ids'][0]
        print(f"      Number of agents: {len(agent_ids)}")
        print(f"      Agent IDs: {agent_ids[:5]}...")
    
    print("\n" + "="*60)
    print("✅ Quick start demo completed!")
    print("="*60)
    print("\nNext steps:")
    print("1. Open 'prosim_demo/load_prosim_instruct_520k.ipynb' for interactive exploration")
    print("2. Check 'prosim_demo/cfg/no_text.yaml' for configuration options")
    print("3. Use prosim/demo/vis.py functions for visualization")


if __name__ == "__main__":
    main()
