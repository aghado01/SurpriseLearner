# How to Invite a Collaborator - Complete Answer

## The Quick Answer

To invite a collaborator to your GitHub repository:

1. **Navigate to your repository**: `https://github.com/aghado01/SurpriseLearner`
2. **Click the "Settings" tab** (top navigation bar)
3. **Click "Collaborators and teams"** (left sidebar under "Access")
4. **Click "Add people"**
5. **Enter their GitHub username or email address**
6. **Choose permission level** (Read/Write/Maintain/Admin)
7. **Click "Add [username] to this repository"**

The collaborator will receive an email invitation that they must accept to gain access.

## Documentation Created

I've created comprehensive documentation for collaboration on the SurpriseLearner project:

### 📋 Quick Reference
- **[docs/INVITE_COLLABORATOR_QUICKREF.md](docs/INVITE_COLLABORATOR_QUICKREF.md)**: One-page reference for inviting collaborators

### 📖 Detailed Guides
- **[docs/COLLABORATION_GUIDE.md](docs/COLLABORATION_GUIDE.md)**: Complete collaboration guide with troubleshooting
- **[CONTRIBUTING.md](CONTRIBUTING.md)**: Updated contributing guidelines with collaboration info
- **[README.md](README.md)**: Added collaboration section to main project documentation

## Project-Specific Considerations

For the SurpriseLearner project, consider these permission levels:

| Role | Permission | Best For |
|------|------------|----------|
| **Research Collaborator** | Read | Academic review of neuroscience algorithms |
| **Software Developer** | Write | Contributing to adaptive Bayesian models |
| **Technical Lead** | Maintain | Managing memory orchestration architecture |
| **DevOps/Admin** | Admin | CI/CD pipeline and repository management |

## Alternative Methods

### Using GitHub CLI
```bash
# Install GitHub CLI: https://cli.github.com/
gh api repos/aghado01/SurpriseLearner/collaborators/USERNAME \
  --method PUT --field permission=push
```

### Repository Access URL
Direct link to collaborator settings:
```
https://github.com/aghado01/SurpriseLearner/settings/access
```

## What Happens Next

1. **Collaborator receives email** with invitation
2. **They accept the invitation** via email or GitHub
3. **Repository appears** in their GitHub account
4. **They can clone and contribute** based on permission level

## Need Help?

- **Troubleshooting**: Check [docs/COLLABORATION_GUIDE.md](docs/COLLABORATION_GUIDE.md)
- **Development Setup**: See [CONTRIBUTING.md](CONTRIBUTING.md)
- **Project Architecture**: Review the memory orchestration patterns in the repository

---
*This documentation was created specifically for the SurpriseLearner adaptive Bayesian learning project with its unique memory orchestration and neuroscience-inspired development workflows.*