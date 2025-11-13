# DQN Work Sample: CartPole Demo

This repository contains a standalone Deep Q-Network (DQN) implementation showcasing my reinforcement learning coding style and best practices.

## Highlights
- Experience replay buffer implementation
- Target network with soft (tau) updates
- Epsilon-greedy exploration with exponential decay
- Gradient clipping for stable training
- Clean, modular code with comments

## Requirements
- Python 3.8+
- torch
- gymnasium (or gym)
- numpy

Install dependencies:
    pip install torch gymnasium numpy

## Run the Demo
    python DQN_Work_Sample_CartPole.py

The script trains a DQN agent on CartPole-v1, printing progress every 10 episodes and evaluating performance after training.

## Notes
The same structure and techniques will be applied to adapt the DQN algorithm for your pricing environment.
