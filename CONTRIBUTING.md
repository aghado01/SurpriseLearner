# Contributing to SurpriseLearner

Welcome to the SurpriseLearner project! This repository implements an adaptive Bayesian learning framework combining neuroscience-inspired surprise detection with advanced memory orchestration for AI-assisted development workflows.

## Quick Start for New Contributors

### 🤝 How to Become a Collaborator

**Repository Owner Instructions:**
1. Go to [Settings → Collaborators and teams](https://github.com/aghado01/SurpriseLearner/settings/access)
2. Click "Add people" 
3. Enter the GitHub username or email
4. Select appropriate permission level (Read/Write/Maintain/Admin)
5. Send invitation

**For Invited Collaborators:**
1. Check your email for the GitHub invitation
2. Accept the invitation to gain repository access
3. Clone the repository: `git clone https://github.com/aghado01/SurpriseLearner.git`

📖 **Detailed Guide:** See [docs/COLLABORATION_GUIDE.md](docs/COLLABORATION_GUIDE.md) for comprehensive collaboration instructions.

## Development Environment Setup

### Prerequisites
- **Python 3.11+** with PyTorch for adaptive Bayesian learning models
- **PowerShell 7+** for memory orchestration and automation tools
- **Git** configured with your GitHub credentials

### Installation
```bash
cd SurpriseLearner
pip install -r requirements.txt

# Verify PowerShell 7+ for memory orchestration features
pwsh --version
```

## Project Architecture Overview

### Core Components
- **`adaptive_bayesian_driver/`**: Main Python package with LC-NE inspired models
- **`.copilot/helpers/`**: PowerShell automation and diagnostic tools
- **`memory/`**: Four-tier memory orchestration system
- **`tests/`**: Comprehensive test suites for both Python and PowerShell components

### Development Standards
- **Python**: Type hints mandatory, CUDA-first development with CPU fallback
- **PowerShell**: Version 7+ required, complete bracket closure patterns
- **Memory Integration**: All components must support hierarchical memory system

## Contribution Workflow

### 1. Branch Strategy
- `main`: Production-ready code (protected)
- `feature/description`: New features and enhancements
- `memory/scope-change`: Memory orchestration improvements
- `experiment/topic`: Research and experimental work

### 2. Making Changes
1. Create feature branch: `git checkout -b feature/your-feature`
2. Follow coding standards in `.github/instructions/`
3. Write tests for new functionality
4. Run linters and tests before committing
5. Create pull request with detailed description

### 3. Code Review Process
- All changes require pull request reviews
- Focus on minimal, surgical modifications
- Maintain compatibility with memory orchestration patterns
- Ensure CUDA/CPU compatibility for ML components

## Repository-Specific Guidelines

### For ML/Python Contributors
- Follow patterns in `.github/instructions/project-python.instructions.md`
- Implement proper device management (CUDA/CPU fallback)
- Use RecursiveBayesianLearner patterns for consistency
- Include comprehensive error handling and logging

### For PowerShell/Automation Contributors  
- Follow standards in `.github/instructions/powershell.instructions.md`
- Use `#Requires -Version 7.0` directive
- Implement complete bracket closure in nested blocks
- Support `-WhatIf` parameter for safe operations

### For Memory Orchestration Contributors
- Review `.github/instructions/memory.instructions.md`
- Maintain compatibility with four-tier memory architecture
- Support session continuity and context migration
- Implement atomic file operations for reliability

## Testing and Quality Assurance

### Running Tests
```bash
# Python tests
python -m pytest tests/ -v

# PowerShell tests (if Pester is available)
pwsh -c "Invoke-Pester tests/"

# Comprehensive testing
python tests/comprehensive_test.py
```

### Code Quality
- Run pre-commit hooks: `pre-commit run --all-files`
- Follow existing code style and patterns
- Maintain backward compatibility when possible

## Getting Help

### Resources
- **Documentation**: Check `docs/` directory for guides
- **Issues**: Search existing issues before creating new ones
- **Discussions**: Use GitHub Discussions for architecture questions
- **Code Examples**: Review `notebooks/` for implementation patterns

### Communication Channels
- GitHub Issues: Bug reports and feature requests
- Pull Request Reviews: Code-specific discussions  
- GitHub Discussions: Architecture and research collaboration

## Recognition and Attribution

Contributors to the SurpriseLearner project are recognized through:
- GitHub contributor statistics
- Changelog documentation
- Research publication acknowledgments (for significant algorithmic contributions)

Thank you for contributing to the advancement of neuroscience-inspired adaptive learning systems! 🧠🚀