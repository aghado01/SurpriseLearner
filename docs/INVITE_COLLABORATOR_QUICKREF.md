# GitHub Collaborator Invitation - Quick Reference

## 📋 Quick Steps to Invite a Collaborator

### Using GitHub Web Interface (Easiest Method)

1. **Go to Repository Settings**
   ```
   https://github.com/aghado01/SurpriseLearner/settings/access
   ```

2. **Click "Add people"**

3. **Enter collaborator info:**
   - GitHub username (e.g., `@username`)
   - Email address

4. **Choose permission level:**
   - 📖 **Read**: View and clone only
   - ✏️ **Write**: Can contribute code 
   - 🔧 **Maintain**: Manage issues + write access
   - 👑 **Admin**: Full repository control

5. **Send invitation**

### Permission Recommendations for SurpriseLearner Project

| Role | Permission | Use Case |
|------|------------|----------|
| Research Collaborator | **Read** | Academic review of algorithms |
| Developer | **Write** | Contributing to adaptive Bayesian models |
| Tech Lead | **Maintain** | Managing memory orchestration |
| DevOps/Infrastructure | **Admin** | CI/CD and repository management |

## 🔧 Using GitHub CLI (Command Line)

```bash
# Install GitHub CLI first: https://cli.github.com/

# Navigate to repo directory
cd SurpriseLearner

# Add collaborator with write access
gh api repos/aghado01/SurpriseLearner/collaborators/USERNAME \
  --method PUT \
  --field permission=push

# Examples:
gh api repos/aghado01/SurpriseLearner/collaborators/john_doe --method PUT --field permission=push
gh api repos/aghado01/SurpriseLearner/collaborators/jane_smith --method PUT --field permission=admin
```

## 📧 What Happens After Invitation?

1. **Collaborator receives email** with invitation link
2. **They must accept** via email or GitHub notifications
3. **Repository appears** in their GitHub account
4. **They can clone/contribute** based on permission level

## ⚠️ Troubleshooting

| Problem | Solution |
|---------|----------|
| Can't find Settings tab | Must be repository owner/admin |
| Invitation not received | Check spam folder, verify email |
| Permission denied | Check collaborator permission level |
| Can't access private repo | Ensure invitation was accepted |

## 📚 Full Documentation

- **Detailed Guide**: [docs/COLLABORATION_GUIDE.md](docs/COLLABORATION_GUIDE.md)
- **Contributing**: [CONTRIBUTING.md](CONTRIBUTING.md)
- **Project Setup**: [README.md](README.md)

---
*For the SurpriseLearner adaptive Bayesian learning project*