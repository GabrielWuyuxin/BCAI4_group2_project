# Reproduce the corresponding participant-centered report panel.
script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])
source(file.path(dirname(normalizePath(script)), "within_person.R"))
run_correlation("01_reward_heart", "history_mean_actual_reward", "heart_exploration", "Prior mean reward", "Exploration heart rate", "-0.1937", "0.000552", FALSE)
