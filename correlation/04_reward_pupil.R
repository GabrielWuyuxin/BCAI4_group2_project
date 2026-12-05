# Reproduce the corresponding participant-centered report panel.
script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])
source(file.path(dirname(normalizePath(script)), "within_person.R"))
run_correlation("04_reward_pupil", "history_mean_actual_reward", "pupil_exploration", "Prior mean reward", "Exploration pupil size", "-0.0186", "0.504", TRUE)
