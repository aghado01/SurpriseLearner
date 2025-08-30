# src/main.py
import yaml
import torch
import matplotlib.pyplot as plt
from environment.scene_generator import ForkSceneGenerator
from models.bayesian_learner import RecursiveBayesianLearner

def main():
    # Load configuration
    with open('configs/experiment_config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    # Initialize components
    scene_generator = ForkSceneGenerator(config)
    learner = RecursiveBayesianLearner(config)

    # Generate scene sequence
    print("Generating scene sequence...")
    scene_data = scene_generator.generate_scene_sequence(
        length=config['task_parameters']['scene_duration']
    )

    # Process through learner
    print("Processing through Bayesian learner...")
    results = learner.process_scene_sequence(
        scene_data['scenes'],
        scene_data['metadata']
    )

    # Analyze results
    analyze_results(results, scene_data, config)

def analyze_results(results, scene_data, config):
    """Analyze and visualize results"""
    # Calculate performance
    actions = results['actions']
    correct_actions = results['correct_actions']
    performance = sum(a == c for a, c in zip(actions, correct_actions)) / len(actions)

    print(f"Overall Performance: {performance:.3f}")

    # Plot bias tracking
    plt.figure(figsize=(15, 10))

    plt.subplot(2, 3, 1)
    bias_history = [h['current_bias'] for h in scene_data['bias_history']]
    plt.plot(bias_history)
    plt.title('Time-Varying Bias')
    plt.ylabel('P(left cue)')

    plt.subplot(2, 3, 2)
    plt.plot(results['reconstruction_errors'])
    plt.title('Reconstruction Error')
    plt.ylabel('Error')

    plt.subplot(2, 3, 3)
    plt.plot(results['surprise_signals'])
    plt.title('Surprise Signals')
    plt.ylabel('Surprise')

    plt.subplot(2, 3, 4)
    plt.plot(results['context_uncertainty'])
    plt.title('Context Uncertainty')
    plt.ylabel('Uncertainty')

    # Performance by context bias
    plt.subplot(2, 3, 5)
    bias_bins = np.linspace(0.2, 0.8, 10)
    bin_performance = []
    for i in range(len(bias_bins)-1):
        mask = [(b >= bias_bins[i] and b < bias_bins[i+1])
                for b in bias_history]
        if sum(mask) > 0:
            perf = sum(a == c for a, c, m in zip(actions, correct_actions, mask) if m) / sum(mask)
            bin_performance.append(perf)
        else:
            bin_performance.append(0)

    plt.bar(range(len(bin_performance)), bin_performance)
    plt.title('Performance by Bias Context')
    plt.xlabel('Bias Level')
    plt.ylabel('Performance')

    # Example scenes
    plt.subplot(2, 3, 6)
    example_scene = scene_data['scenes'][100]
    plt.imshow(example_scene, cmap='gray')
    plt.title('Example Scene')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
