from setuptools import setup

package_name = 'mpa_light_ik_sim'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='asilia',
    maintainer_email='tesla0131@ajou.ac.kr',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'ik_sim = mpa_light_ik_sim.ik_sim:main',
            'ik_sim_to_real = mpa_light_ik_sim.ik_sim_to_real:main',
            'ik_sim_topic_controller = mpa_light_ik_sim.ik_sim_topic_controller:main',
        ],
    },
)
