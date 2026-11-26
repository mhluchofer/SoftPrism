from  softprism.hardware.sensor import Sensor
from softprism.hardware.system_motors import SystemMotors
import numpy as np
import pandas as pd

# Knowing the Inclination and Orientation of the sensor, with a prevoius motor position

# Motors
motors = SystemMotors(3)  # instantiate SystemMotors class >> number of motors
motors.loadMotors([1, 2, 3], "SoftNeckMotorConfig.json")  # motor's ids
motors.startMotors()  # start motors
motors.setupPositionsMode(6, 6)

# Sensor
mi_sensor = Sensor()
mi_sensor.sensorStream()



motors.setPositions([0, 0, 0])  # set motors to initial position

for i in np.arange(0, 300, 0.001):
    inclination, orientation = mi_sensor.readSensorNeck(mi_sensor)  # new method of teh sensor class

    print("Inclination: ", round(inclination, 1),
          " Orientation: ", round(orientation, 1))



