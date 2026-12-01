from app.agent.profiles.communication import COMMUNICATION_AGENT_PROFILE
from app.agent.profiles.email import EMAIL_AGENT_PROFILE
from app.agent.profiles.planning import PLANNING_AGENT_PROFILE


AGENT_PROFILES = {
    PLANNING_AGENT_PROFILE["name"]: PLANNING_AGENT_PROFILE,
    COMMUNICATION_AGENT_PROFILE["name"]: COMMUNICATION_AGENT_PROFILE,
    EMAIL_AGENT_PROFILE["name"]: EMAIL_AGENT_PROFILE,
}